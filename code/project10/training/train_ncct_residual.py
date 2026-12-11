#!/usr/bin/env python3
"""NCCT-anchored residual network and masked training loss."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NCCTResidualNet(nn.Module):
    """Predict a normalized-HU residual conditioned on GI masks and phase."""

    def __init__(self, channels=32, phases=5):
        super().__init__()
        self.phase = nn.Embedding(phases, channels)
        self.features = nn.Sequential(
            nn.Conv3d(6, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.output = nn.Conv3d(channels, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, ncct, organ_labels, phase):
        if organ_labels.ndim == 5:
            organ_labels = organ_labels[:, 0]
        one_hot = F.one_hot(organ_labels.long(), num_classes=5).permute(0, 4, 1, 2, 3)
        features = self.features(torch.cat((ncct, one_hot.to(ncct.dtype)), dim=1))
        features = features + self.phase(phase.long())[:, :, None, None, None]
        return ncct + self.output(F.silu(features))


def masked_residual_loss(prediction, target, support, organ_labels, source=None):
    """L1 and multiscale finite-difference loss within observed support."""
    support = support.bool()
    if not support.any():
        raise ValueError("No observed target voxels")
    error = (prediction - target).abs()
    labels = organ_labels if organ_labels.ndim == 5 else organ_labels[:, None]
    organ = support & (labels > 0)
    l1 = error[support].mean()
    organ_loss = error[organ].mean() if organ.any() else error.new_zeros(())
    enhancement_loss = error.new_zeros(())
    if source is not None:
        # Dataset normalization is HU / 2000, so 20 HU is 0.01.
        source_hu = source * 2000.0
        enhancement = support & (source_hu >= -100) & (source_hu <= 400)
        enhancement &= (target - source).abs() > 0.01
        if enhancement.any():
            enhancement_loss = error[enhancement].mean()
    edge_terms = []
    for scale in (1, 2):
        pred = prediction if scale == 1 else F.avg_pool3d(prediction, scale)
        ref = target if scale == 1 else F.avg_pool3d(target, scale)
        valid = support if scale == 1 else F.avg_pool3d(support.float(), scale) == 1
        for axis in (2, 3, 4):
            upper = [slice(None)] * 5
            lower = [slice(None)] * 5
            upper[axis] = slice(1, None)
            lower[axis] = slice(None, -1)
            upper, lower = tuple(upper), tuple(lower)
            edge_support = valid[upper] & valid[lower]
            if edge_support.any():
                edge_error = ((pred[upper] - pred[lower]) - (ref[upper] - ref[lower])).abs()
                edge_terms.append(edge_error[edge_support].mean())
    if not edge_terms:
        raise ValueError("No supported neighboring voxels for gradient loss")
    gradient = torch.stack(edge_terms).mean()
    return l1 + organ_loss + enhancement_loss + gradient


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_input_arguments(parser):
    parser.add_argument("--manifest", default="results/project10/manifests/registration_log_audited.csv")
    parser.add_argument("--splits", default="results/project10/manifests/audited_splits.json")
    parser.add_argument("--segmenter", default="results/mednext_phase2/fold_0/best_mednext_phase2.pt")
    parser.add_argument("--mask-dir", default="results/totalseg_gi_masks")
    parser.add_argument("--totalseg-task", choices=("gi", "total", "total_v1"), default="total")


def split_indices(df, splits):
    """Verify the partition against the rows actually loaded by the dataset."""
    if not {"train", "validation"} <= set(splits) <= {"train", "validation", "test"}:
        raise ValueError("Unexpected split names")
    if df.pair_id.duplicated().any() or not (df.audit_status == "scored").all():
        raise ValueError("Require unique, scored pairs")
    seen_pairs, seen_patients, indices = set(), set(), {}
    for part, entry in splits.items():
        wanted = entry["pair_ids"]
        rows = df[df.pair_id.astype(str).isin(wanted)]
        patients = set(rows.patient_id.astype(str).str.strip())
        if len(rows) != len(wanted) or set(wanted) & seen_pairs:
            raise ValueError(f"Missing, duplicate or overlapping pairs in {part}")
        if patients != set(entry["patient_ids"]) or patients & seen_patients:
            raise ValueError(f"Missing or overlapping patients in {part}")
        if part != "test" and rows.empty:
            raise ValueError(f"Empty {part} split")
        seen_pairs.update(wanted)
        seen_patients.update(patients)
        indices[part] = rows.index.tolist()
    if seen_pairs != set(df.pair_id.astype(str)):
        raise ValueError("Scored pairs without split assignment")
    return indices


def load_inputs(args):
    from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
    from project10.training.build_audited_manifest import verify_audited_inputs

    verify_audited_inputs(args.manifest, args.splits, args.mask_dir, args.totalseg_task)
    dataset = MultiphasePairedDataset(registration_csv=args.manifest, base_dir=".",
                                     mask_dir=args.mask_dir, totalseg_task=args.totalseg_task)
    splits = json.loads(Path(args.splits).read_text())["splits"]
    indices = split_indices(dataset.df, splits)
    provenance = {
        "manifest_sha256": sha256(args.manifest), "splits_sha256": sha256(args.splits),
        "segmenter_sha256": sha256(args.segmenter), "totalseg_task": args.totalseg_task,
        "trainer_sha256": sha256(__file__),
    }
    return dataset, indices, provenance


def load_segmenter(path, device):
    from nnunet_mednext import create_mednext_v1
    segmenter = create_mednext_v1(num_input_channels=1, num_classes=5, model_id="B",
                                  kernel_size=3, deep_supervision=False).to(device).eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    segmenter.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return segmenter


def segmentation_scorer(target_hu, support, affine, segmenter, device):
    """Segment the registered reference once per pair on the MedNeXt grid."""
    from monai.data import MetaTensor
    from monai.transforms import Orientation, Spacing
    from project10.evaluation.run_clinical_turing_test import (
        compute_clinical_organ_metrics, run_model_inference,
    )
    orient = Orientation(axcodes="RAS", labels=None)
    spacing = Spacing(pixdim=(1.5, 1.5, 2.0), padding_mode="border")

    def prep(volume, mode="bilinear"):
        image = MetaTensor(torch.from_numpy(np.ascontiguousarray(volume[None])), affine=affine)
        return spacing(orient(image), mode=mode).numpy()[0]

    ref_seg = run_model_inference(prep(target_hu), segmenter, device)
    seg_support = prep(support.astype(np.float32), "nearest") > 0.5

    def score(pred_hu):
        pred_seg = run_model_inference(prep(pred_hu), segmenter, device)
        scores, _, _ = compute_clinical_organ_metrics(ref_seg, pred_seg, support_mask=seg_support)
        return scores["mean_turing_dice"]
    return score


def atomic_save(payload, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def export_training_state(out, history, winners):
    # The last checkpoint is authoritative if a job stopped during export.
    log = out / "residual_training_log.csv"
    tmp = log.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "val_hu", "val_dice", "val_phase", "arterial_hu", "portal_pairs", "dice_pairs"])
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(log)
    for key, payload in winners.items():
        atomic_save(payload, out / f"best_residual_{key}.pt")


def main():
    parser = argparse.ArgumentParser()
    add_input_arguments(parser)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--out-dir", default="results/project10/checkpoints/ncct_residual_v1")
    parser.add_argument("--resume", default="", help="Path to this run's last_residual.pt")
    args = parser.parse_args()
    if min(args.epochs, args.val_interval) < 1:
        parser.error("epochs and validation interval must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "last_residual.pt"
    if not args.resume and any(out.glob("*residual*")):
        raise FileExistsError("Use a new output directory or resume last_residual.pt")
    dataset, indices, provenance = load_inputs(args)
    provenance.update(epochs=args.epochs, val_interval=args.val_interval, seed=42, lr=1e-4)
    model = NCCTResidualNet().to(device)
    segmenter = load_segmenter(args.segmenter, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    history, winners = [], {}
    if args.resume:
        if Path(args.resume).resolve() != latest.resolve():
            raise ValueError("Only same-run last_residual.pt can resume training")
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if checkpoint.get("provenance") != provenance:
            raise ValueError("Checkpoint inputs or configuration changed")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        history, winners = checkpoint["history"], checkpoint["winners"]
        export_training_state(out, history, winners)
    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        losses = []
        print(f"Epoch {epoch}/{args.epochs}: starting {len(indices['train'])} training pairs", flush=True)
        for step, index in enumerate(torch.randperm(len(indices["train"])).tolist(), start=1):
            batch = dataset[indices["train"][index]]
            source = batch["ncct"][None].to(device)
            target = batch["target"][None].to(device)
            mask = batch["mask"][None].to(device)
            support = batch["target_support"][None].to(device)
            phase = batch["phase_id"][None].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = model(source, mask, phase)
                loss = masked_residual_loss(pred.float(), target, support, mask, source=source)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            if step == 1 or step % 10 == 0 or step == len(indices["train"]):
                print(f"Epoch {epoch}: {step}/{len(indices['train'])} pairs, mean loss {np.mean(losses):.5f}", flush=True)
        scheduler.step()
        result = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            model.eval()
            records = []
            with torch.inference_mode():
                for step, index in enumerate(indices["validation"], start=1):
                    batch = dataset[index]
                    row = dataset.df.iloc[index]
                    source = batch["ncct"][None].to(device)
                    target = batch["target"][None].to(device)
                    mask = batch["mask"][None].to(device)
                    phase = batch["phase_id"][None].to(device)
                    pred = model(source, mask, phase).float()
                    src_hu = source.cpu().numpy()[0, 0] * 2000
                    target_hu = target.cpu().numpy()[0, 0] * 2000
                    pred_hu = pred.cpu().numpy()[0, 0] * 2000
                    if not np.isfinite(pred_hu).all():
                        raise ValueError("Non-finite residual prediction")
                    pred_hu = np.clip(pred_hu, -1000, 2000)
                    support = batch["target_support"][0].numpy().astype(bool)
                    tissue = support & (src_hu > -175) & (src_hu < 250)
                    if not tissue.any():
                        raise ValueError(f"Empty tissue support: {row['pair_id']}")
                    affine = batch["target"].affine.cpu().numpy()
                    score = segmentation_scorer(target_hu, support, affine, segmenter, device)
                    roi = tissue & (batch["mask"][0].numpy() > 0)
                    if not roi.any():
                        roi = tissue
                    records.append({"patient": row["patient_id"], "phase_id": int(batch["phase_id"]),
                        "hu": float(np.abs(pred_hu[tissue] - target_hu[tissue]).mean()),
                        "dice": score(pred_hu),
                        "phase_error": abs(float((pred_hu[roi] - target_hu[roi]).mean()))})
                    print(f"Epoch {epoch}: validation {step}/{len(indices['validation'])} pairs", flush=True)
            portal = [r for r in records if r["phase_id"] == 3]
            arterial = [r for r in records if r["phase_id"] in (1, 2)]
            eligible = [r for r in portal if np.isfinite(r["dice"])]
            if not eligible:
                raise ValueError("Missing portal-venous validation metrics")
            # Average within each patient before computing the validation mean.
            def patient_mean(records, key):
                groups = {}
                for r in records:
                    groups.setdefault(r["patient"], []).append(r[key])
                return float(np.mean([np.mean(v) for v in groups.values()]))
            hu = patient_mean(portal, "hu")
            dice = patient_mean(eligible, "dice")
            phase_error = patient_mean(portal, "phase_error")
            composite = hu / 106.0 + (1.0 - dice) + phase_error / 106.0
            result.update(val_hu=hu, val_dice=dice, val_phase=phase_error,
                          portal_pairs=len(portal), dice_pairs=len(eligible),
                          arterial_hu=patient_mean(arterial, "hu") if arterial else "")
            for key, value in (("hu", hu), ("dice", dice), ("composite", composite)):
                if not np.isfinite(value):
                    raise ValueError(f"Invalid validation metric {key}")
                if key not in winners or (value > winners[key]["value"] if key == "dice"
                                          else value < winners[key]["value"]):
                    winners[key] = {
                        "model": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch, "metrics": result, "provenance": provenance,
                        "criterion": key, "value": float(value),
                    }
        history.append(result)
        atomic_save({"model": model.state_dict(), "epoch": epoch, "metrics": result,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict(), "provenance": provenance,
                     "history": history, "winners": winners, "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state()}, latest)
        export_training_state(out, history, winners)
        print(result, flush=True)


if __name__ == "__main__":
    main()
