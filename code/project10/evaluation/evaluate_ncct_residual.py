#!/usr/bin/env python3
"""Matched evaluation on fully supported 128³ crops. Run with PYTHONPATH=code."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from project10.training.train_ncct_residual import (
    NCCTResidualNet, add_input_arguments, load_inputs, load_segmenter,
    segmentation_scorer, sha256,
)

ORGANS = ("stomach", "duodenum", "small_bowel", "colon")
METRICS = ("tissue_mae_hu", "enhancement_bias_abs_hu", "ssim", "psnr_db",
           "segmentation_dice", *(f"{organ}_mae_hu" for organ in ORGANS))


def arrays(batch):
    source = batch["ncct"][0].numpy() * 2000
    target = batch["target"][0].numpy() * 2000
    support = batch["target_support"][0].numpy().astype(bool)
    if not support.all():
        raise ValueError("Full target support required for 3D SSIM")
    tissue = support & (source > -175) & (source < 250)
    if not tissue.any():
        raise ValueError("No observed source soft tissue")
    return source, target, support, tissue


def fit_offsets(dataset, train_indices):
    """Learn mean enhancement per phase, giving each training patient one vote."""
    grouped = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(list)
    for index in train_indices:
        batch = dataset[index]
        source, target, _, tissue = arrays(batch)
        patient = dataset.df.iloc[index]["patient_id"]
        offset = float((target - source)[tissue].mean())
        grouped[batch["phase"]][patient].append(offset)
        pooled[patient].append(offset)
    pooled_offset = float(np.mean([np.mean(v) for v in pooled.values()]))
    return {phase: float(np.mean([np.mean(v) for v in patients.values()]))
            for phase, patients in grouped.items()}, pooled_offset


def metrics(prediction, target, tissue, labels, score):
    from skimage.metrics import structural_similarity

    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction")
    error = prediction - target
    mse = float(np.mean(error ** 2))
    # Absolute difference in mean enhancement (pred-source) - (target-source).
    result = {
        "tissue_mae_hu": float(np.abs(error[tissue]).mean()),
        "enhancement_bias_abs_hu": abs(float(error[tissue].mean())),
        "ssim": float(structural_similarity(target, prediction, data_range=3000.0)),
        "psnr_db": float(10 * np.log10(3000.0 ** 2 / max(mse, 1e-12))),
        "segmentation_dice": float(score(prediction)),
    }
    for label, name in enumerate(ORGANS, 1):
        roi = labels == label
        result[f"{name}_mae_hu"] = float(np.abs(error[roi]).mean()) if roi.any() else None
    if not np.isfinite(result["segmentation_dice"]):
        result["segmentation_dice"] = None  # No eligible organ in the reference segmentation.
    if any(v is not None and not np.isfinite(v) for v in result.values()):
        raise ValueError("Non-finite evaluation metric")
    return result


def bootstrap(values):
    """Fixed-seed percentile intervals across patients, no interval for n < 2."""
    n = len(values)
    result = {"mean": float(np.mean(values)) if n else None, "ci95": None, "n_patients": n}
    if n > 1:
        samples = np.random.default_rng(42).choice(values, size=(2000, n)).mean(axis=1)
        result["ci95"] = np.percentile(samples, [2.5, 97.5]).tolist()
    return result


def summarize(rows, methods):
    """Average pairs within each patient and phase before paired comparisons."""
    by_phase, differences = {}, {}
    for phase in sorted({r["phase"] for r in rows}):
        by_phase[phase] = {m: {} for m in methods}
        differences[phase] = {m: {} for m in methods if m != "residual"}
        for metric in METRICS:
            groups = defaultdict(lambda: defaultdict(list))
            for row in rows:
                if row["phase"] == phase and row[metric] is not None:
                    groups[row["patient_id"]][row["method"]].append(row[metric])
            if any(set(g) != set(methods) or len({len(v) for v in g.values()}) != 1
                   for g in groups.values()):
                raise ValueError(f"Unmatched metric {metric} in {phase}")
            means = {m: [float(np.mean(g[m])) for g in groups.values()] for m in methods}
            for method, values in means.items():
                by_phase[phase][method][metric] = bootstrap(values)
                if method != "residual":
                    diff = np.subtract(means["residual"], values)
                    differences[phase][method][metric] = bootstrap(diff)
    return by_phase, differences


def load_diffusion(directory, row, batch, affine, config, files, audit):
    """Allow only matched outputs of the repository sampler, never resize by array index."""
    import nibabel as nib

    name = Path(row["out_reg_path"]).name.removesuffix("_reg.nii.gz")
    path = directory / f"{name}_synthetic_contrast.nii.gz"
    sidecar = directory / f"{name}_provenance.json"
    metadata = json.loads(sidecar.read_text())
    if (metadata["pair_name"] != name or metadata["subject_p0"] != row["subject_p0"]
            or metadata["target_phase"] != int(batch["phase_id"])):
        raise ValueError(f"Diffusion identity/phase mismatch for {name}")
    if name in files or metadata["totalseg_task"] != audit["totalseg_task"]:
        raise ValueError(f"Duplicate diffusion output or changed mask mapping for {name}")
    pair_files = audit["pair_files"][str(row["pair_id"])]
    for key, field in (("ncct", "source"), ("mask", "mask")):
        if audit["files"][pair_files[field]] != metadata[f"{key}_sha256"]:
            raise ValueError(f"Diffusion {key} has changed for {name}")
    for field in ("diffusion_checkpoint_sha256", "ae_checkpoint_sha256", "num_steps",
                  "ddim_clamp", "latent_scale_factor", "code_version", "totalseg_task"):
        if metadata[field] in ("", None) or config.setdefault(field, metadata[field]) != metadata[field]:
            raise ValueError(f"Missing or inconsistent diffusion {field}")
    if not files:
        for field in ("diffusion_checkpoint", "ae_checkpoint"):
            if sha256(metadata[field]) != metadata[field + "_sha256"]:
                raise ValueError(f"Diffusion input changed: {field}")
    image = nib.load(path)
    if image.shape != tuple(batch["target"].shape[1:]) or not np.allclose(
            image.affine, affine, atol=1e-4, rtol=0):
        raise ValueError(f"Diffusion crop is not on audited NCCT grid for {name}")
    files[name] = {"volume_sha256": sha256(path), "sidecar_sha256": sha256(sidecar)}
    return image.get_fdata(dtype=np.float32)


@torch.inference_mode()
def main():
    import nibabel as nib

    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--diffusion-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Evaluation directory must be empty: {out}")
    dataset, indices, provenance = load_inputs(args)
    evaluation = indices.get(args.split)
    if not evaluation:
        raise ValueError(f"No pairs in {args.split}")
    checkpoint_hash = sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(checkpoint["provenance"].get(k) != v for k, v in provenance.items()):
        raise ValueError("Checkpoint provenance mismatch")
    device = torch.device("cuda")
    model = NCCTResidualNet().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    segmenter = load_segmenter(args.segmenter, device)
    offsets, pooled_offset = fit_offsets(dataset, indices["train"])
    fallback_phases = set()
    audit = json.loads(Path(args.splits).read_text())
    predictions = out / "predictions"
    predictions.mkdir(parents=True)
    rows, diffusion_config, diffusion_files, prediction_hashes = [], {}, {}, {}
    for step, index in enumerate(evaluation, 1):
        row = dataset.df.iloc[index]
        pair = str(row["pair_id"])
        if not pair or Path(pair).name != pair:
            raise ValueError("Invalid pair identifier")
        batch = dataset[index]
        phase = batch["phase"]
        source, target, support, tissue = arrays(batch)
        affine = batch["target"].affine.cpu().numpy()
        score = segmentation_scorer(target, support, affine, segmenter, device)
        shifted = source.copy()
        if phase not in offsets:
            fallback_phases.add(phase)
        shifted[tissue] += offsets.get(phase, pooled_offset)
        pred = model(*(batch[k][None].to(device) for k in ("ncct", "mask", "phase_id")))
        if not torch.isfinite(pred).all():
            raise ValueError(f"Non-finite residual prediction for {pair}")
        residual = np.clip(pred[0, 0].cpu().numpy() * 2000, -1000, 2000)
        volumes = {"ncct": source, "phase_shift": np.clip(shifted, -1000, 2000),
                   "residual": residual}
        if args.diffusion_dir:
            volumes["diffusion"] = load_diffusion(
                args.diffusion_dir, row, batch, affine, diffusion_config, diffusion_files, audit)
        for method, volume in volumes.items():
            scores = metrics(volume, target, tissue, batch["mask"][0].numpy(), score)
            rows.append({"pair_id": pair, "patient_id": str(row["patient_id"]),
                         "phase": phase, "method": method, **scores})
        path = predictions / f"{pair}_synthetic_contrast.nii.gz"
        nib.save(nib.Nifti1Image(residual, affine), path)
        prediction_hashes[pair] = sha256(path)
        print(f"Scored {step}/{len(evaluation)}", flush=True)
    methods = list(volumes)
    by_phase, differences = summarize(rows, methods)
    summary = {
        "split": args.split, "provenance": checkpoint["provenance"],
        "checkpoint_sha256": checkpoint_hash, "epoch": checkpoint["epoch"],
        "criterion": checkpoint["criterion"], "offsets_hu": offsets,
        "pooled_training_offset_hu": pooled_offset, "pooled_fallback_phases": sorted(fallback_phases),
        "n_pairs": len(evaluation), "n_patients": len({r["patient_id"] for r in rows}),
        "methods": methods, "by_phase": by_phase, "residual_minus_baseline": differences,
        "prediction_sha256": prediction_hashes, "diffusion_config": diffusion_config,
        "diffusion_files": diffusion_files,
        "scope": "Residual-model split only. Diffusion may have trained on these patients. "
                 "Segmentation Dice measures model agreement. SSIM and PSNR use full supported "
                 "crops and a 3000 HU range. Tissue is source HU in (-175, 250).",
    }
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "summary.json")


if __name__ == "__main__":
    main()
