#!/usr/bin/env python3
"""NCCT-anchored residual network and masked training loss."""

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


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    import numpy as np
    from monai.data import MetaTensor
    from monai.transforms import Orientation, Spacing
    from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
    from project10.evaluation.run_clinical_turing_test import (
        compute_clinical_organ_metrics, create_mednext_v1, run_model_inference,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--out-dir", default="results/project10/checkpoints/ncct_residual_v1")
    parser.add_argument("--resume", default="", help="Continue from a saved residual model checkpoint")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda")
    dataset = MultiphasePairedDataset(
        registration_csv="results/project10/manifests/registration_log_audited.csv",
        base_dir=".", mask_dir="results/totalseg_gi_masks", totalseg_task="total")
    splits = json.loads(Path("results/project10/manifests/audited_splits.json").read_text())["splits"]
    indices = {}
    for part in ("train", "validation"):
        wanted = set(splits[part]["pair_ids"])
        indices[part] = [i for i, row in dataset.df.iterrows()
                         if row["pair_id"] in wanted and row["audit_status"] == "scored"]
        if len(indices[part]) != len(wanted):
            raise ValueError(f"Split {part} does not match manifest")
    model = NCCTResidualNet().to(device)
    segmenter = create_mednext_v1(num_input_channels=1, num_classes=5, model_id="B",
                                  kernel_size=3, deep_supervision=False).to(device).eval()
    state = torch.load("results/mednext_phase2/fold_0/best_mednext_phase2.pt", map_location="cpu")
    state = state.get("model_state_dict", state)
    segmenter.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    orient = Orientation(axcodes="RAS", labels=None)
    spacing = Spacing(pixdim=(1.5, 1.5, 2.0), padding_mode="border")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        start_epoch = int(checkpoint["epoch"])
        if all(k in checkpoint for k in ("optimizer", "scheduler", "scaler")):
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
        else:
            # Historical checkpoint has model weights only; reproduce the scheduled LR.
            scheduler.last_epoch = start_epoch
            lr = scheduler.base_lrs[0] * (1 + np.cos(np.pi * start_epoch / args.epochs)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            print("Historical checkpoint: optimizer and scaler restarted; LR restored to schedule", flush=True)
        print(f"Resuming after epoch {start_epoch} from {args.resume}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = {"hu": float("inf"), "dice": float("-inf"), "composite": float("inf")}
    log_path = out / "residual_training_log.csv"
    with log_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "val_hu", "val_dice", "val_phase", "arterial_hu"])
        writer.writeheader()
        stream.flush()
        for epoch in range(start_epoch + 1, args.epochs + 1):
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
                        support = batch["target_support"][0].numpy().astype(bool)
                        tissue = support & (src_hu > -175) & (src_hu < 250)
                        if not tissue.any():
                            raise ValueError(f"Empty tissue support: {row['pair_id']}")
                        affine = batch["target"].affine.cpu().numpy()
                        def prep(volume, mode="bilinear"):
                            return spacing(orient(MetaTensor(np.ascontiguousarray(volume[None]), affine=affine)), mode=mode).numpy()[0]
                        ref_seg = run_model_inference(prep(target_hu), segmenter, device)
                        pred_seg = run_model_inference(prep(pred_hu), segmenter, device)
                        seg_support = prep(support.astype(np.float32), "nearest") > 0.5
                        scores, _, _ = compute_clinical_organ_metrics(ref_seg, pred_seg, support_mask=seg_support)
                        roi = tissue & (batch["mask"][0].numpy() > 0)
                        if not roi.any():
                            roi = tissue
                        records.append({"patient": row["patient_id"], "phase": row["phase_target"],
                            "hu": float(np.abs(pred_hu[tissue] - target_hu[tissue]).mean()),
                            "dice": scores["mean_turing_dice"],
                            "phase_error": abs(float((pred_hu[roi] - target_hu[roi]).mean()))})
                        print(f"Epoch {epoch}: validation {step}/{len(indices['validation'])} pairs", flush=True)
                portal = [r for r in records if "ven" in r["phase"].lower()]
                arterial = [r for r in records if "arterial" in r["phase"].lower()]
                if not portal or any(not np.isfinite(r["dice"]) for r in portal):
                    raise ValueError("Missing portal-venous validation metrics")
                # Average within each patient before computing the validation mean.
                def patient_mean(records, key):
                    groups = {}
                    for r in records:
                        groups.setdefault(r["patient"], []).append(r[key])
                    return float(np.mean([np.mean(v) for v in groups.values()]))
                hu = patient_mean(portal, "hu")
                dice = patient_mean(portal, "dice")
                phase_error = patient_mean(portal, "phase_error")
                composite = hu / 106.0 + (1.0 - dice) + phase_error / 106.0
                result.update(val_hu=hu, val_dice=dice, val_phase=phase_error,
                              arterial_hu=patient_mean(arterial, "hu") if arterial else "")
                payload = {"model": model.state_dict(), "epoch": epoch, "metrics": result}
                for key, value, improved in (
                    ("hu", hu, hu < best["hu"]), ("dice", dice, dice > best["dice"]),
                    ("composite", composite, composite < best["composite"])):
                    if improved:
                        best[key] = value
                        torch.save(payload, out / f"best_residual_{key}.pt")
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": result,
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict()}, out / "last_residual.pt")
            writer.writerow(result)
            stream.flush()
            print(result, flush=True)


if __name__ == "__main__":
    main()
