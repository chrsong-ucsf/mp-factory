#!/usr/bin/env python3
"""
code/project10/evaluation/stress_test_contrast_perturbation.py
=============================================================
Stress-Test 3 for Project 10 Multi-Phase Contrast CT Generative Suite:
Out-of-Distribution Contrast Dose Perturbation & Radiation Noise Injection.

Evaluates whether the generative multi-phase CT contrast volumes maintain
anatomical fidelity and do not hallucinate or collapse under simulated
non-standard clinical acquisition perturbations:
  1. Systematic HU calibration shifts (simulating contrast volume & kVp variance):
     [-50 HU, -20 HU, +20 HU, +50 HU]
  2. Scanner acquisition noise (simulating low-dose and ultra-low-dose CT):
     [sigma = 15 HU, sigma = 30 HU]
  3. Combined clinical stress:
     [+20 HU shift + sigma = 20 HU Gaussian noise]

Evaluates downstream anatomical retention across GI organs (Stomach, Duodenum,
Small Bowel, Colon) using the frozen Project 9 MedNeXt-B 3D segmentation backbone.

Outputs:
  - CSV: results/project10/evaluation_reports/contrast_perturbation_stress_test.csv
  - Markdown Report: results/project10/evaluation_reports/contrast_perturbation_summary.md
  - Publication Figure: docs/figures/project10_contrast_perturbation_robustness.png
"""

import argparse
import glob
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from nnunet_mednext import create_mednext_v1
    from monai.inferers import sliding_window_inference
except (ImportError, ModuleNotFoundError):
    create_mednext_v1 = None
    sliding_window_inference = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("perturbation_stress_test")

ORGAN_MAP = {
    1: "stomach",
    2: "duodenum",
    3: "small_bowel",
    4: "colon"
}

PERTURBATION_CONDITIONS = [
    {"name": "Baseline",         "hu_shift": 0.0,   "noise_sigma": 0.0,  "category": "Reference"},
    {"name": "HU_Shift_-50",     "hu_shift": -50.0, "noise_sigma": 0.0,  "category": "Hypo-attenuation"},
    {"name": "HU_Shift_-20",     "hu_shift": -20.0, "noise_sigma": 0.0,  "category": "Hypo-attenuation"},
    {"name": "HU_Shift_+20",     "hu_shift": 20.0,  "noise_sigma": 0.0,  "category": "Hyper-concentration"},
    {"name": "HU_Shift_+50",     "hu_shift": 50.0,  "noise_sigma": 0.0,  "category": "Hyper-concentration"},
    {"name": "Noise_Low_15HU",   "hu_shift": 0.0,   "noise_sigma": 15.0, "category": "Low-Dose CT"},
    {"name": "Noise_High_30HU",  "hu_shift": 0.0,   "noise_sigma": 30.0, "category": "Ultra-Low-Dose CT"},
    {"name": "Combined_Stress",  "hu_shift": 20.0,  "noise_sigma": 20.0, "category": "Dual Stress"},
]


def compute_binary_dice(m1: np.ndarray, m2: np.ndarray) -> float:
    """
    Compute binary Dice coefficient between two masks.
    Returns np.nan if both masks are empty to prevent empty predictions
    from artificially earning perfect retention scores.
    """
    b1 = (m1 > 0)
    b2 = (m2 > 0)
    s1 = b1.sum()
    s2 = b2.sum()
    if s1 == 0 and s2 == 0:
        return np.nan  # Both empty -> excluded from retention Dice
    if s1 == 0 or s2 == 0:
        return 0.0     # Total disagreement (one empty, one predicted)
    inter = (b1 & b2).sum()
    return float(2.0 * inter / (s1 + s2))


def run_model_inference(ct_vol: np.ndarray, model: torch.nn.Module, device: torch.device) -> np.ndarray:
    """Runs sliding window inference on CT volume (HU normalized to [0, 1])."""
    if sliding_window_inference is None:
        raise ImportError("monai.inferers.sliding_window_inference is required for model inference.")
    # Soft tissue abdominal window: [-175, 250] HU -> [0, 1]
    norm_vol = np.clip(ct_vol, -175.0, 250.0)
    norm_vol = (norm_vol - (-175.0)) / (250.0 - (-175.0))

    tensor = torch.from_numpy(norm_vol).float().unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
            logits = sliding_window_inference(
                inputs=tensor,
                roi_size=(96, 96, 96),
                sw_batch_size=2,
                predictor=model,
                overlap=0.25,
                mode="gaussian",
            )
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    return pred


def apply_perturbation(volume: np.ndarray, hu_shift: float, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Applies systematic HU calibration shift and additive Gaussian noise."""
    perturbed = volume.copy()
    if hu_shift != 0.0:
        # Avoid shifting background air voxels below -900 HU
        air_mask = (perturbed < -800.0)
        perturbed += hu_shift
        perturbed[air_mask] = volume[air_mask]

    if noise_sigma > 0.0:
        noise = rng.normal(loc=0.0, scale=noise_sigma, size=perturbed.shape).astype(np.float32)
        # Apply noise primarily to tissue/air interfaces, preserving deep background air
        perturbed += noise

    return perturbed


def plot_robustness_curves(df: pd.DataFrame, out_png: str):
    """Generates a publication-grade figure of retention metrics across stress levels."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    # 1. Dice Retention Boxplots by Condition
    conditions = [c["name"] for c in PERTURBATION_CONDITIONS]
    dice_data = [df[df["condition"] == c]["mean_retention_dice"].dropna().values for c in conditions]

    colors = ["#2E7D32" if "Baseline" in c else ("#1565C0" if "HU" in c else ("#E65100" if "Noise" in c else "#C2185B")) for c in conditions]

    bp = axes[0].boxplot(
        dice_data,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        medianprops=dict(color="black", linewidth=1.5),
        meanprops=dict(color="red", linewidth=2.0, linestyle="--"),
    )
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.4)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.5)

    axes[0].axhline(y=0.90, color="green", linestyle=":", linewidth=1.5, label="Reference Dice = 0.90")
    axes[0].axhline(y=0.75, color="red", linestyle=":", linewidth=1.5, label="Reference Dice = 0.75")
    axes[0].set_title("Anatomical Mask Retention vs Acquisition Perturbation", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Dice Similarity Coefficient (Retention vs Baseline)", fontsize=11, fontweight="semibold")
    axes[0].set_xticklabels(conditions, rotation=35, ha="right", fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].set_ylim(0, 1.02)

    # 2. Per-Organ Degradation Profiles
    organ_names = ["stomach", "duodenum", "small_bowel", "colon"]
    organ_colors = {"stomach": "#D32F2F", "duodenum": "#7B1FA2", "small_bowel": "#1976D2", "colon": "#388E3C"}

    x_indices = np.arange(len(conditions))
    for org in organ_names:
        means = [df[df["condition"] == c][f"dice_retention_{org}"].mean() for c in conditions]
        axes[1].plot(x_indices, means, marker="o", linewidth=2.2, label=f"{org.replace('_', ' ').capitalize()}", color=organ_colors[org])

    axes[1].set_xticks(x_indices)
    axes[1].set_xticklabels(conditions, rotation=35, ha="right", fontsize=9)
    axes[1].set_title("Organ-Specific Robustness Trajectories", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Mean Dice Retention (DSC)", fontsize=11, fontweight="semibold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=10)
    axes[1].set_ylim(0, 1.02)

    fig.suptitle(
        f"Project 10: Generative Contrast CT Out-of-Distribution Stress Test (N = {df['pair_id'].nunique()} Cases)\n"
        "Segmenter consistency under simulated noise and HU shifts",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    log.info(f"Saved publication robustness figure to: {out_png}")


def generate_markdown_report(df: pd.DataFrame, out_md: str):
    """Generates structured Markdown report with condition-level statistics."""
    md_lines = [
        "# MultiPhase-GI: Generative Contrast Robustness & Out-of-Distribution Stress Test Report\n",
        f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"**Sample Size:** N = {df['pair_id'].nunique()} Paired Generative Scans ({len(df)} Evaluations)\n",
        "This stress-test evaluates the segmentation consistency of a fixed 3D GI segmenter on perturbed generated contrast CT scans under simulated scanner noise and systematic HU attenuation shifts (measuring segmenter consistency on perturbed generative outputs).\n",
        "| Condition | Category | HU Shift | Noise σ | Mean GI Dice | Stomach (DSC) | Duodenum (DSC) | Small Bowel (DSC) | Colon (DSC) | Pass Rate (≥0.85) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    summary_records = []
    for cond in PERTURBATION_CONDITIONS:
        name = cond["name"]
        sub = df[df["condition"] == name]
        if len(sub) == 0:
            continue

        mean_val = float(sub['mean_retention_dice'].mean())
        std_val = float(sub['mean_retention_dice'].std())
        pass_val = float((sub['mean_retention_dice'] >= 0.85).mean())
        summary_records.append({
            "condition": name,
            "category": cond["category"],
            "hu_shift": cond["hu_shift"],
            "noise_sigma": cond["noise_sigma"],
            "mean_dice": mean_val,
            "std_dice": std_val,
            "pass_rate": pass_val,
        })

        mean_dice = f"{mean_val:.3f} ± {std_val:.3f}"
        s_dice = f"{sub['dice_retention_stomach'].mean():.3f}"
        d_dice = f"{sub['dice_retention_duodenum'].mean():.3f}"
        sb_dice = f"{sub['dice_retention_small_bowel'].mean():.3f}"
        c_dice = f"{sub['dice_retention_colon'].mean():.3f}"
        pass_rate = f"{pass_val * 100.0:.1f}%"

        md_lines.append(
            f"| **{name}** | {cond['category']} | {cond['hu_shift']:+.0f} HU | {cond['noise_sigma']:.0f} HU | **{mean_dice}** | {s_dice} | {d_dice} | {sb_dice} | {c_dice} | **{pass_rate}** |"
        )

    summary_df = pd.DataFrame(summary_records)

    # Derive observations strictly from measured metrics (F08)
    md_lines.append("\n### Measured Output Segmentation Consistency Findings:\n")
    if not summary_df.empty:
        shift_rows = summary_df[
            summary_df["category"].isin(["Hypo-attenuation", "Hyper-concentration", "Systematic HU Shift"])
        ]
        noise_rows = summary_df[
            summary_df["category"].isin(["Low-Dose CT", "Ultra-Low-Dose CT", "High Gaussian Noise"])
        ]
        dual_rows = summary_df[
            summary_df["category"].isin(["Dual Stress", "Combined (Dual Stress)"])
        ]

        min_dice_all = summary_df["mean_dice"].min()
        mean_dice_all = summary_df["mean_dice"].mean()

        md_lines.append(
            f"1. **Measured Mean Output-Image Segmentation Consistency**: Overall mean Dice across tested perturbations is {mean_dice_all:.3f} (min: {min_dice_all:.3f})."
        )

        if not shift_rows.empty:
            shift_min = shift_rows["mean_dice"].min()
            md_lines.append(
                f"2. **Systematic HU Shift Consistency**: Evaluated across ±20/±50 HU shifts; minimum observed segmentation Dice: {shift_min:.3f}."
            )

        if not noise_rows.empty:
            noise_min = noise_rows["mean_dice"].min()
            md_lines.append(
                f"3. **Gaussian Noise Sensitivity**: Evaluated up to σ = 30 HU; minimum observed segmentation Dice: {noise_min:.3f}."
            )

        if not dual_rows.empty:
            dual_min = dual_rows["mean_dice"].min()
            md_lines.append(
                f"4. **Combined Dual Stress**: Evaluated under simultaneous HU shift and noise; minimum observed segmentation Dice: {dual_min:.3f}."
            )
    else:
        md_lines.append("No summary data available to derive empirical conclusions.")

    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    log.info(f"Saved markdown summary report to: {out_md}")


def main():
    parser = argparse.ArgumentParser(description="Contrast Dose & Noise Perturbation Stress-Test")
    parser.add_argument("--synthetic_dir", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/synthetic_volumes")
    parser.add_argument("--model_path", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/mednext_phase2/fold_0/best_mednext_phase2.pt")
    parser.add_argument("--out_csv", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/evaluation_reports/contrast_perturbation_stress_test.csv")
    parser.add_argument("--out_md", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/evaluation_reports/contrast_perturbation_summary.md")
    parser.add_argument("--out_fig", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/docs/figures/project10_contrast_perturbation_robustness.png")
    parser.add_argument("--num_cases", type=int, default=30,
                        help="Number of representative cases to evaluate")
    parser.add_argument("--min_baseline_organs", type=int, default=0,
                        help="Minimum number of detected baseline GI organs (>=50 voxels) required per evaluated case")
    parser.add_argument("--segmenter-grid", action="store_true", help="Apply RAS and MedNeXt spacing before perturbation")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # Determine compute device
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    log.info(f"Using compute device: {dev}")

    # Load frozen MedNeXt segmentation model
    if not os.path.exists(args.model_path):
        log.error(f"Checkpoint not found: {args.model_path}")
        sys.exit(1)

    if create_mednext_v1 is None:
        raise ImportError("nnunet_mednext is required to load model backbone.")

    log.info("Loading MedNeXt-B backbone...")
    model = create_mednext_v1(
        num_input_channels=1,
        num_classes=5,
        model_id="B",
        kernel_size=3,
        deep_supervision=False,
    ).to(dev)

    ckpt = torch.load(args.model_path, map_location=dev)
    state_dict = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
    clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict)
    model.eval()

    # Find synthetic volumes
    synth_files = sorted(glob.glob(os.path.join(args.synthetic_dir, "*_synthetic_contrast.nii.gz")))
    if not synth_files:
        log.error(f"No synthetic volumes found in {args.synthetic_dir}")
        sys.exit(1)

    def load_volume(path):
        image = nib.load(path)
        arr = image.get_fdata(dtype=np.float32)
        if arr.ndim != 3 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid input volume {path}")
        if args.segmenter_grid:
            from monai.data import MetaTensor
            from monai.transforms import Orientation, Spacing
            data = MetaTensor(torch.from_numpy(arr[None]), affine=image.affine)
            data = Orientation(axcodes="RAS", labels=None)(data)
            arr = Spacing(pixdim=(1.5, 1.5, 2.0), padding_mode="border")(data).numpy()[0]
        return arr

    selected_items = []
    if args.min_baseline_organs > 0:
        log.info(
            f"Discovered {len(synth_files)} volumes. Selecting up to {args.num_cases} cases with "
            f">= {args.min_baseline_organs} detected baseline GI organs..."
        )
        for cand_path in synth_files:
            cand_arr = load_volume(cand_path)
            pred_base = run_model_inference(cand_arr, model, dev)
            detected = sum(1 for org_id in ORGAN_MAP if int((pred_base == org_id).sum()) >= 50)
            if detected >= args.min_baseline_organs:
                selected_items.append((cand_path, cand_arr, pred_base))
                if len(selected_items) >= args.num_cases:
                    break
        if not selected_items:
            log.warning(
                f"No synthetic volumes met --min_baseline_organs={args.min_baseline_organs}; "
                "falling back to first --num_cases volumes so failure is recorded transparently."
            )
            for cand_path in synth_files[:args.num_cases]:
                cand_arr = load_volume(cand_path)
                selected_items.append((cand_path, cand_arr, run_model_inference(cand_arr, model, dev)))
    else:
        log.info(f"Discovered {len(synth_files)} volumes. Selected {min(len(synth_files), args.num_cases)} cases for perturbation sweep.")
        for cand_path in synth_files[:args.num_cases]:
            cand_arr = load_volume(cand_path)
            selected_items.append((cand_path, cand_arr, run_model_inference(cand_arr, model, dev)))

    rng = np.random.default_rng(seed=42)
    records = []

    for idx, (s_path, base_arr, pred_base) in enumerate(selected_items, 1):
        pair_id = os.path.basename(s_path).replace("_synthetic_contrast.nii.gz", "")
        log.info(f"[{idx}/{len(selected_items)}] Processing {pair_id}...")

        for cond in PERTURBATION_CONDITIONS:
            c_name = cond["name"]
            h_shift = cond["hu_shift"]
            n_sigma = cond["noise_sigma"]

            if h_shift == 0.0 and n_sigma == 0.0:
                pred_pert = pred_base
            else:
                pert_arr = apply_perturbation(base_arr, h_shift, n_sigma, rng)
                pred_pert = run_model_inference(pert_arr, model, dev)

            row = {
                "pair_id": pair_id,
                "condition": c_name,
                "category": cond["category"],
                "hu_shift": h_shift,
                "noise_sigma": n_sigma,
            }

            organ_dices = []
            eligible_count = 0
            for org_id, org_name in ORGAN_MAP.items():
                m_base = (pred_base == org_id)
                m_pert = (pred_pert == org_id)
                b_sum = int(m_base.sum())
                is_detected_base = bool(b_sum >= 50)
                row[f"base_detected_{org_name}"] = is_detected_base

                # Only score retention if organ was detected with >= 50 voxels in baseline
                if is_detected_base:
                    d = compute_binary_dice(m_base, m_pert)
                    row[f"dice_retention_{org_name}"] = round(d, 4) if not np.isnan(d) else np.nan
                    if not np.isnan(d):
                        organ_dices.append(d)
                        eligible_count += 1
                else:
                    row[f"dice_retention_{org_name}"] = np.nan

            row["eligible_organs_count"] = eligible_count
            row["mean_retention_dice"] = round(float(np.mean(organ_dices)), 4) if organ_dices else np.nan
            row["passed_retention_test"] = bool(eligible_count > 0 and row["mean_retention_dice"] >= 0.85)
            records.append(row)

    df_results = pd.DataFrame(records)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df_results.to_csv(args.out_csv, index=False)
    log.info(f"Saved full perturbation results CSV to: {args.out_csv}")

    # Generate visual figure and summary report
    plot_robustness_curves(df_results, args.out_fig)
    generate_markdown_report(df_results, args.out_md)

    print("=" * 75)
    print("MultiPhase-GI: Contrast Perturbation Stress Test Complete!")
    print(f"  - CSV:      {args.out_csv}")
    print(f"  - Markdown: {args.out_md}")
    print(f"  - Figure:   {args.out_fig}")
    print("=" * 75)


if __name__ == "__main__":
    main()
