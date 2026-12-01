#!/usr/bin/env python3
"""
code/prediction/predict_jhu_cohort.py
=====================================
Targeted native-grid inference and Phase-2 ensemble consensus generation over all 11
JHU radiologist-corrected benchmark scans (5 independent patients).

Addresses the CancerVerse_dbox exclusion where 10/11 JHU scans reside outside dbox:
  1. Discovers raw CT volumes across multiple root directories (and optionally pulls
     missing JHU scans via --hf_repo into JHU_data_radiologist_corrected/cts).
  2. Emits a machine-readable CT availability manifest (--manifest_out).
  3. Runs native-grid probability-resampled sliding-window inference (--save_probs)
     with Fold-0 Phase-2 MedNeXt-B and Swin-UNETR checkpoints (strictly held-out for
     BDMAP_00394224, which hashes to Fold 0).
  4. Calls evaluate_multi_model_ensemble.evaluate_subject across
     [TotalSegmentator, MedNeXt, Swin-UNETR] to materialize Phase-2 consensus masks.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import nibabel.processing as nip
import numpy as np
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JHU_SUBJECT_IDS: List[str] = [
    "BDMAP_00242113",
    "BDMAP_00242114",
    "BDMAP_00242115",
    "BDMAP_00242116",
    "BDMAP_00242131",
    "BDMAP_00242132",
    "BDMAP_00242133",
    "BDMAP_00242134",
    "BDMAP_00242135",
    "BDMAP_00242136",
    "BDMAP_00394224",
]
ORGAN_NAMES = {0: "background", 1: "stomach", 2: "duodenum", 3: "small_bowel", 4: "colon"}


def discover_jhu_cts(
    ct_dirs: List[str],
    subject_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], List[str]]:
    """Search candidate CT directories in order for the 11 canonical JHU scans."""
    targets = list(subject_ids or JHU_SUBJECT_IDS)
    found: Dict[str, str] = {}
    missing: List[str] = []

    for sid in targets:
        matched: Optional[str] = None
        for root in ct_dirs:
            if not root or not os.path.isdir(root):
                continue
            candidates = [
                os.path.join(root, sid, "ct.nii.gz"),
                os.path.join(root, sid, "img.nii.gz"),
                os.path.join(root, f"{sid}.nii.gz"),
                os.path.join(root, f"{sid}_ct.nii.gz"),
            ]
            for cand in candidates:
                if os.path.isfile(cand):
                    matched = cand
                    break
            if matched is not None:
                break
        if matched is not None:
            found[sid] = matched
        else:
            missing.append(sid)

    return found, missing


def fetch_missing_jhu_from_hf(
    missing_subjects: List[str],
    hf_repo: str,
    dest_dir: str,
) -> None:
    """Optionally download missing JHU CT volumes from HuggingFace Hub."""
    if not hf_repo or not missing_subjects:
        return
    from huggingface_hub import snapshot_download

    os.makedirs(dest_dir, exist_ok=True)
    patterns = []
    for sid in missing_subjects:
        patterns.extend([f"{sid}/**", f"*{sid}*.nii*"])
    print(f"[HF Fetch] Downloading {len(missing_subjects)} missing JHU scans from {hf_repo} -> {dest_dir}", flush=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="dataset",
        local_dir=dest_dir,
        allow_patterns=patterns,
    )


def find_totalseg_mask(totalseg_dir: str, subject_id: str) -> Optional[str]:
    """Locate a TotalSegmentator mask matching subject_id."""
    if not totalseg_dir or not os.path.isdir(totalseg_dir):
        return None
    for cand in (
        os.path.join(totalseg_dir, f"{subject_id}_gi_mask.nii.gz"),
        os.path.join(totalseg_dir, f"{subject_id}_mask.nii.gz"),
        os.path.join(totalseg_dir, f"{subject_id}.nii.gz"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _build_preprocessing():
    from monai.transforms import (
        Compose,
        EnsureChannelFirstd,
        EnsureTyped,
        LoadImaged,
        Orientationd,
        ScaleIntensityRanged,
        Spacingd,
    )

    return Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
            ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
            EnsureTyped(keys=["image"]),
        ]
    )


def _load_clean_state_dict(ckpt_path: str, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
    else:
        sd = ckpt
    if any(str(k).startswith("module.") for k in sd.keys()):
        sd = {str(k).replace("module.", "", 1): v for k, v in sd.items()}
    return sd


def _run_model_on_cts(
    model: torch.nn.Module,
    model_label: str,
    ct_map: Dict[str, str],
    out_dir: str,
    device: torch.device,
    roi_size: Tuple[int, int, int],
    sw_batch_size: int,
    overlap: float,
    overwrite: bool,
) -> Dict[str, str]:
    """Run sliding-window inference + physical probability resampling on discovered JHU CTs."""
    from monai.inferers import sliding_window_inference

    os.makedirs(out_dir, exist_ok=True)
    transform = _build_preprocessing()
    outputs: Dict[str, str] = {}

    for sid, ct_path in sorted(ct_map.items()):
        out_mask_path = os.path.join(out_dir, f"{sid}_gi_seg.nii.gz")
        out_prob_path = os.path.join(out_dir, f"{sid}_gi_probs.npz")

        if os.path.isfile(out_mask_path) and os.path.isfile(out_prob_path) and not overwrite:
            print(f"  [{model_label}] [SKIP] {sid} (already exists)", flush=True)
            outputs[sid] = out_mask_path
            continue

        print(f"  [{model_label}] [RUN ] {sid} <- {ct_path}", flush=True)
        data_dict = transform({"image": ct_path})
        img_tensor = data_dict["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda"):
                    pred_logits = sliding_window_inference(
                        inputs=img_tensor,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=model,
                        overlap=overlap,
                    )
            else:
                pred_logits = sliding_window_inference(
                    inputs=img_tensor,
                    roi_size=roi_size,
                    sw_batch_size=sw_batch_size,
                    predictor=model,
                    overlap=overlap,
                )

        probs_t = torch.softmax(pred_logits[0], dim=0).cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(probs_t)):
            raise ValueError(f"Non-finite softmax probabilities for {model_label} / {sid}")

        if hasattr(data_dict["image"], "affine"):
            resampled_affine = data_dict["image"].affine.cpu().numpy()
        elif "affine" in getattr(data_dict["image"], "meta", {}):
            res_aff = data_dict["image"].meta["affine"]
            resampled_affine = res_aff.numpy() if hasattr(res_aff, "numpy") else np.asarray(res_aff)
        else:
            resampled_affine = np.eye(4)

        orig_nii = nib.load(ct_path)
        native_probs = np.zeros((5,) + orig_nii.shape[:3], dtype=np.float32)
        for c in range(5):
            ch_nii = nib.Nifti1Image(probs_t[c], affine=resampled_affine)
            ch_native = nip.resample_from_to(ch_nii, orig_nii, order=1).get_fdata(dtype=np.float32)
            native_probs[c] = np.maximum(0.0, ch_native)

        prob_sum = np.sum(native_probs, axis=0)
        support_mask = (prob_sum > 1e-4).astype(np.uint8)
        prob_sum_safe = np.where(prob_sum > 1e-4, prob_sum, 1.0)
        native_probs = native_probs / prob_sum_safe
        native_probs[0] = np.where(support_mask == 1, native_probs[0], 1.0)
        for c in range(1, 5):
            native_probs[c] = np.where(support_mask == 1, native_probs[c], 0.0)

        native_pred_np = np.argmax(native_probs, axis=0).astype(np.uint8)
        nib.save(nib.Nifti1Image(native_pred_np, affine=orig_nii.affine, header=orig_nii.header), out_mask_path)

        probs_f16 = native_probs.astype(np.float16)
        disk_pred = np.argmax(probs_f16.astype(np.float32), axis=0).astype(np.uint8)
        if not np.array_equal(disk_pred, native_pred_np):
            probs_to_save = native_probs
            precision_stored = "float32"
        else:
            probs_to_save = probs_f16
            precision_stored = "float16"

        np.savez_compressed(
            out_prob_path,
            probs=probs_to_save,
            affine=orig_nii.affine,
            shape=np.array(orig_nii.shape[:3]),
            spacing=np.array(orig_nii.header.get_zooms()[:3]),
            channel_order=np.array([0, 1, 2, 3, 4]),
            support_mask=support_mask,
            precision=precision_stored,
            coordinate_space="native_ct_scanner",
        )
        labels = [ORGAN_NAMES.get(int(u), str(u)) for u in np.unique(native_pred_np)]
        print(f"    Saved {out_mask_path} | Organs: {labels}", flush=True)
        outputs[sid] = out_mask_path

    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Phase-2 Fold-0 JHU Cohort Inference & Ensemble Consensus")
    p.add_argument(
        "--ct_dirs",
        nargs="+",
        default=[
            "/mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox",
            "/mnt/scratch/user/chrsong/CancerVerse_data",
            "/mnt/scratch/user/chrsong/mp-factory/JHU_data_radiologist_corrected/cts",
        ],
        help="Directories to search in priority order for JHU raw CT volumes",
    )
    p.add_argument("--hf_repo", type=str, default="", help="Optional HF dataset repo ID to pull missing JHU scans")
    p.add_argument(
        "--hf_dest_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/JHU_data_radiologist_corrected/cts",
        help="Destination directory for optional HuggingFace CT downloads",
    )
    p.add_argument(
        "--manifest_out",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/jhu_cohort_ct_availability.json",
        help="Output JSON summarizing found vs missing JHU raw CT volumes",
    )
    p.add_argument("--require_all_11", action="store_true", help="Fail with FileNotFoundError if fewer than 11 CTs exist")
    p.add_argument(
        "--mednext_ckpt",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/mednext_phase2/fold_0/best_mednext_phase2.pt",
    )
    p.add_argument(
        "--swin_ckpt",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_phase2/fold_0/best_swin_unetr_phase2.pt",
    )
    p.add_argument(
        "--mednext_out_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/mednext_phase2_predictions",
    )
    p.add_argument(
        "--swin_out_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_phase2_predictions",
    )
    p.add_argument(
        "--totalseg_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/totalseg_gi_masks_bdmap",
    )
    p.add_argument(
        "--ensemble_out_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/ensemble_phase2_out",
    )
    p.add_argument("--model_id", type=str, default="B")
    p.add_argument("--kernel_size", type=int, default=3)
    p.add_argument("--roi_size", type=int, nargs=3, default=[96, 96, 96])
    p.add_argument("--sw_batch_size", type=int, default=4)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--manifest_only", action="store_true", help="Only write availability manifest without running models")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    found_cts, missing_subjects = discover_jhu_cts(args.ct_dirs)
    if args.hf_repo and missing_subjects:
        fetch_missing_jhu_from_hf(missing_subjects, args.hf_repo, args.hf_dest_dir)
        search_dirs = list(args.ct_dirs)
        if args.hf_dest_dir not in search_dirs:
            search_dirs.append(args.hf_dest_dir)
        found_cts, missing_subjects = discover_jhu_cts(search_dirs)

    manifest_payload = {
        "total_jhu_subjects": len(JHU_SUBJECT_IDS),
        "found_count": len(found_cts),
        "missing_count": len(missing_subjects),
        "ct_dirs_searched": args.ct_dirs,
        "found_cts": found_cts,
        "missing_subjects": missing_subjects,
        "mednext_ckpt": args.mednext_ckpt,
        "swin_ckpt": args.swin_ckpt,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w", encoding="utf-8") as mf:
        json.dump(manifest_payload, mf, indent=2)

    print(
        f"[JHU Cohort] Found {len(found_cts)}/{len(JHU_SUBJECT_IDS)} raw CTs | "
        f"Missing: {len(missing_subjects)} -> {args.manifest_out}",
        flush=True,
    )
    if missing_subjects:
        print(f"  Missing JHU subjects: {missing_subjects}", flush=True)

    if args.require_all_11 and missing_subjects:
        raise FileNotFoundError(
            f"Missing {len(missing_subjects)}/11 JHU raw CTs required by --require_all_11: {missing_subjects}"
        )

    if args.manifest_only or not found_cts:
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[JHU Cohort] Running inference on device: {device}", flush=True)

    med_outputs: Dict[str, str] = {}
    swin_outputs: Dict[str, str] = {}

    if os.path.isfile(args.mednext_ckpt):
        from nnunet_mednext import create_mednext_v1

        med_model = create_mednext_v1(
            num_input_channels=1,
            num_classes=5,
            model_id=args.model_id,
            kernel_size=args.kernel_size,
            deep_supervision=False,
        ).to(device)
        med_model.load_state_dict(_load_clean_state_dict(args.mednext_ckpt, device))
        med_model.eval()
        med_outputs = _run_model_on_cts(
            med_model,
            "MedNeXt_Phase2",
            found_cts,
            args.mednext_out_dir,
            device,
            tuple(args.roi_size),
            args.sw_batch_size,
            args.overlap,
            args.overwrite,
        )
    else:
        print(f"[WARNING] MedNeXt checkpoint missing, skipping MedNeXt inference: {args.mednext_ckpt}", flush=True)

    if os.path.isfile(args.swin_ckpt):
        from monai.networks.nets import SwinUNETR

        swin_model = SwinUNETR(
            in_channels=1,
            out_channels=5,
            feature_size=48,
            use_checkpoint=True,
            spatial_dims=3,
        ).to(device)
        swin_model.load_state_dict(_load_clean_state_dict(args.swin_ckpt, device))
        swin_model.eval()
        swin_outputs = _run_model_on_cts(
            swin_model,
            "Swin-UNETR_Phase2",
            found_cts,
            args.swin_out_dir,
            device,
            tuple(args.roi_size),
            args.sw_batch_size,
            args.overlap,
            args.overwrite,
        )
    else:
        print(f"[WARNING] Swin-UNETR checkpoint missing, skipping Swin inference: {args.swin_ckpt}", flush=True)

    # Assemble Phase-2 Ensemble consensus for all JHU subjects that have >=2 models
    from code.evaluation.evaluate_multi_model_ensemble import evaluate_subject

    os.makedirs(args.ensemble_out_dir, exist_ok=True)
    for sid in JHU_SUBJECT_IDS:
        m_files: List[str] = []
        m_names: List[str] = []

        ts_mask = find_totalseg_mask(args.totalseg_dir, sid)
        if ts_mask:
            m_files.append(ts_mask)
            m_names.append("TotalSegmentator")

        med_seg = med_outputs.get(sid) or os.path.join(args.mednext_out_dir, f"{sid}_gi_seg.nii.gz")
        if os.path.isfile(med_seg):
            m_files.append(med_seg)
            m_names.append("MedNeXt")

        swin_seg = swin_outputs.get(sid) or os.path.join(args.swin_out_dir, f"{sid}_gi_seg.nii.gz")
        if os.path.isfile(swin_seg):
            m_files.append(swin_seg)
            m_names.append("Swin-UNETR")

        if len(m_files) >= 2:
            ens_res = evaluate_subject(sid, m_files, m_names, args.ensemble_out_dir)
            print(
                f"  [Ensemble_P2] {sid}: models={m_names} -> {ens_res.get('status')} "
                f"(triage={ens_res.get('triage_category', 'N/A')})",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
