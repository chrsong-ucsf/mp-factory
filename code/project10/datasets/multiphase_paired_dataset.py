"""
code/project10/datasets/multiphase_paired_dataset.py
====================================================
Dataset for Project 10 Phase 3 Stage 2 synthesis.

Reads `results/project10/manifests/registration_log.csv`, filters by status == 'OK',
and yields pairs of (ncct, target, mask).

The output dictionary contains:
    - ncct: Tensor (1, 128, 128, 128)
    - target: Tensor (1, 128, 128, 128)
    - mask: Tensor (1, 128, 128, 128) (organ mask, GI labels 0..4)
    - phase: string (e.g. 'VENOUS')
    - subject_id: string (subject_p0)

Usage:
    from code.project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
    dataset = MultiphasePairedDataset("results/project10/manifests/registration_log.csv")
    sample = dataset[0]
"""

import csv
from functools import partial
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset

from monai.data import MetaTensor
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    ResizeWithPadOrCropd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialCropd,
)

log = logging.getLogger(__name__)


def foreground_crop(data, *, shape):
    """Select a supported crop in the common resampled grid."""
    mask = torch.as_tensor(data["mask"])[0].cpu().numpy()
    support = torch.as_tensor(data["target_support"])[0].cpu().numpy() > 0.5
    size = np.minimum(shape, mask.shape)
    if np.any(size != shape) or not np.any(mask):
        return data
    limit = np.array(mask.shape) - size
    center = limit // 2
    points = np.argwhere(mask > 0)
    candidates = [center, np.clip((points.min(0) + points.max(0) - size) // 2, 0, limit)]
    for organ in np.unique(mask[mask > 0]):
        locations = np.argwhere(mask == organ)
        sample = locations[np.linspace(0, len(locations) - 1, min(48, len(locations)), dtype=int)]
        candidates.extend(np.clip(sample - size // 2, 0, limit))
    best_start = None
    best_score = (0, 0, 0)
    for start in dict.fromkeys(map(tuple, candidates)):
        region = tuple(slice(lo, lo + width) for lo, width in zip(start, size))
        if not support[region].all():
            continue
        patch = mask[region]
        count = int(np.count_nonzero(patch))
        if not count:
            continue
        score = (len(np.unique(patch[patch > 0])), count, -int(np.sum((start - center) ** 2)))
        if score > best_score:
            best_score, best_start = score, start
    if best_start is None:
        from scipy.ndimage import maximum_filter, minimum_filter

        supported = minimum_filter(support, size=tuple(shape), mode="constant", cval=0)
        contains_foreground = maximum_filter(mask > 0, size=tuple(shape), mode="constant", cval=0)
        centers = np.argwhere(supported & contains_foreground)
        if not centers.size:
            raise ValueError("No foreground crop has full observed target support")
        starts = centers - size // 2
        distances = np.sum((starts - center) ** 2, axis=1)
        best_start = tuple(starts[np.argmin(distances)])
    return SpatialCropd(
        keys=("ncct", "target", "mask", "target_support"),
        roi_start=best_start, roi_end=tuple(np.array(best_start) + size),
        allow_missing_keys=True,
    )(data)


class MultiphasePairedDataset(Dataset):
    """
    Dataset for Project 10 Phase 3 Stage 2 multiphase synthesis.
    
    Reads a registration log CSV and constructs paired instances of:
      - Source CT (NCCT/P0 phase)
      - Registered target CT
      - Organ mask (from TotalSegmentator)
      
    All volumes are resampled to 1.5mm isotropic, padded or center-cropped to 128^3,
    and HU values are scaled to [-0.5, 1.0].
    """
    def __init__(
        self,
        registration_csv: str = "results/project10/manifests/registration_log.csv",
        base_dir: str = "/mnt/scratch/user/chrsong/mp-factory",
        mask_dir: str = "results/totalseg_masks",
        target_shape: Tuple[int, int, int] = (128, 128, 128),
        spacing_mm: float = 1.5,
        totalseg_task: Optional[str] = "gi",
        min_patch_overlap: float = 1.0,
        crop_mode: str = "center",
    ):
        """
        Args:
            registration_csv (str): Path to the registration manifest CSV.
            base_dir (str): Base directory of the repository (for resolving absolute paths).
            mask_dir (str): Directory containing TotalSegmentator masks.
            target_shape (tuple): Spatial dimensions for Padding/Cropping.
            spacing_mm (float): Isotropic voxel spacing in mm.
            totalseg_task (str, optional): 'gi', 'total', 'total_v1', or None.
            crop_mode (str): Center crop or supported foreground crop.
            min_patch_overlap (float): Minimum physical target support fraction required in cropped patch (1.0 = full support).
        """
        super().__init__()
        self.base_dir = Path(base_dir).resolve()
        mask_p = Path(mask_dir)
        self.mask_dir = mask_p if mask_p.is_absolute() else (self.base_dir / mask_p).resolve()
        self.target_shape = target_shape
        self.spacing_mm = spacing_mm
        self.totalseg_task = totalseg_task
        self.crop_mode = crop_mode
        self.min_patch_overlap = min_patch_overlap
        if crop_mode not in {"center", "foreground"}:
            raise ValueError(f"Unknown crop_mode {crop_mode!r}")
        
        csv_p = Path(registration_csv)
        csv_path = csv_p if csv_p.is_absolute() else (self.base_dir / csv_p).resolve()
        
        # Load and filter CSV supporting both 15-field named schema and legacy 9-field schema
        _FIELDNAMES_9 = ["pair_id", "patient_id", "subject_p0", "subject_target",
                         "phase_target", "status", "elapsed_sec", "error", "out_reg_path"]
        try:
            with open(csv_path, "r") as f:
                first_line = f.readline()
            has_header = "pair_id" in first_line or "status" in first_line

            if has_header:
                df = pd.read_csv(csv_path)
            else:
                df = pd.read_csv(csv_path, header=None, names=_FIELDNAMES_9)

            allowed_statuses = ["PROVISIONAL_PASS_QA_SCREEN", "OK", "APPROVED_INDEPENDENT_LANDMARK"]
            if 'status' in df.columns:
                self.df = df[df['status'].isin(allowed_statuses)].reset_index(drop=True)
            else:
                log.warning("Column 'status' not found in registration CSV. Using all rows.")
                self.df = df.reset_index(drop=True)

            if len(self.df) == 0:
                raise ValueError(
                    f"Registration CSV at {csv_path} contains 0 eligible pairs matching allowed statuses: {allowed_statuses}"
                )
        except Exception as e:
            log.error(f"Failed to load registration CSV from {csv_path}: {e}")
            raise

        # Validate rows: reject malformed OK rows missing subject_p0
        for idx, row in self.df.iterrows():
            p0 = str(row.get('subject_p0', '')).strip()
            if not p0 or p0.lower() == 'nan':
                raise ValueError(f"Malformed OK row in {csv_path}: missing subject_p0 at index {idx}")

        # MONAI spatial transform pipeline
        self.spatial_transform = Compose([
            Spacingd(
                keys=["ncct", "target", "mask", "target_support"],
                pixdim=(spacing_mm, spacing_mm, spacing_mm),
                mode=("bilinear", "bilinear", "nearest", "nearest"),
                allow_missing_keys=True
            ),
            *([partial(foreground_crop, shape=target_shape)] if crop_mode == "foreground" else []),
            ResizeWithPadOrCropd(
                keys=["ncct", "target"],
                spatial_size=target_shape,
                mode="constant",
                value=-1000.0,
                allow_missing_keys=True
            ),
            ResizeWithPadOrCropd(
                keys=["mask", "target_support"],
                spatial_size=target_shape,
                mode="constant",
                value=0.0,
                allow_missing_keys=True
            ),
            ScaleIntensityRanged(
                keys=["ncct", "target"], 
                a_min=-1000.0, 
                a_max=2000.0, 
                b_min=-0.5, 
                b_max=1.0, 
                clip=True, 
                allow_missing_keys=True
            )
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        subject_p0 = str(row['subject_p0']).strip() if 'subject_p0' in row.index else f"subject_{idx}"
        phase_target = str(row['phase_target']).strip() if 'phase_target' in row.index else 'UNKNOWN'
        
        # 1. Resolve NCCT path
        ncct_path = self.base_dir / "CancerVerse" / "CancerVerse" / subject_p0 / "ct.nii.gz"
        if not ncct_path.exists():
            ncct_path = self.base_dir / "CancerVerse_dbox" / subject_p0 / "ct.nii.gz"
        if not ncct_path.exists():
            raise FileNotFoundError(f"NCCT CT missing for subject {subject_p0} (checked CancerVerse and CancerVerse_dbox)")

        # 2. Resolve Target path
        target_path_raw = str(row['out_reg_path']).strip() if 'out_reg_path' in row.index else ""
        if not target_path_raw:
            raise FileNotFoundError(f"Target CT missing for subject {subject_p0} (empty out_reg_path)")
        target_p = Path(target_path_raw)
        target_path = target_p if target_p.is_absolute() else (self.base_dir / target_p).resolve()
        if not target_path.exists():
            raise FileNotFoundError(f"Target CT missing for subject {subject_p0} at {target_path}")

        # 3. Resolve Mask path
        candidate_names = [
            f"{subject_p0}_gi_mask.nii.gz",
            f"{subject_p0}_mask.nii.gz",
            f"{subject_p0}.nii.gz"
        ]
        mask_path = None
        for c_name in candidate_names:
            p = self.mask_dir / c_name
            if p.exists():
                mask_path = p
                break
        if mask_path is None:
            raise FileNotFoundError(f"Mask file missing for subject {subject_p0} in {self.mask_dir}")

        # 4. Load NCCT volume in physical coordinates
        try:
            ncct_itk = sitk.ReadImage(str(ncct_path))
            ncct_nii = nib.load(str(ncct_path))
            ncct_arr = np.asarray(ncct_nii.dataobj, dtype=np.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to read NCCT CT for subject {subject_p0}: {e}")
        if not np.all(np.isfinite(ncct_arr)):
            raise RuntimeError(f"Non-finite values (NaN/Inf) detected in NCCT CT for subject {subject_p0}")

        # 5. Load Target CT and align to NCCT reference geometry
        try:
            target_nii = nib.load(str(target_path))
            target_arr = np.asarray(target_nii.dataobj, dtype=np.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to read target CT for subject {subject_p0}: {e}")
        if not np.all(np.isfinite(target_arr)):
            raise RuntimeError(f"Non-finite values (NaN/Inf) detected in target CT for subject {subject_p0}")

        try:
            target_itk = sitk.ReadImage(str(target_path))

            # Verify physical overlap between target CT and reference NCCT (F05)
            supp_path = str(target_path).replace(".nii.gz", "_support.nii.gz")
            if os.path.isfile(supp_path):
                raw_supp_itk = sitk.ReadImage(supp_path)
            elif "ct_path_target" in row and os.path.isfile(str(row["ct_path_target"])):
                moving_raw_itk = sitk.ReadImage(str(row["ct_path_target"]))
                raw_supp_itk = sitk.Image(moving_raw_itk.GetSize(), sitk.sitkUInt8)
                raw_supp_itk.CopyInformation(moving_raw_itk)
                raw_supp_itk = sitk.Add(raw_supp_itk, 1)
            else:
                # Distinguish observed data from -1000.0 HU boundary padding
                supp_np = (target_arr > -999.0).astype(np.uint8)
                raw_supp_itk = sitk.GetImageFromArray(supp_np.transpose(2, 1, 0))
                raw_supp_itk.CopyInformation(target_itk)

            # Ensure support image is on reference NCCT physical grid
            if (raw_supp_itk.GetSize() == ncct_itk.GetSize()
                and np.allclose(raw_supp_itk.GetSpacing(), ncct_itk.GetSpacing(), atol=1e-3)
                and np.allclose(raw_supp_itk.GetOrigin(), ncct_itk.GetOrigin(), atol=1e-2)
                and np.allclose(raw_supp_itk.GetDirection(), ncct_itk.GetDirection(), atol=1e-2)):
                res_target_supp = raw_supp_itk
            else:
                resampler_supp = sitk.ResampleImageFilter()
                resampler_supp.SetReferenceImage(ncct_itk)
                resampler_supp.SetInterpolator(sitk.sitkNearestNeighbor)
                resampler_supp.SetDefaultPixelValue(0)
                res_target_supp = resampler_supp.Execute(raw_supp_itk)

            target_overlap_arr = sitk.GetArrayFromImage(res_target_supp)
            overlap_vox = int(np.count_nonzero(target_overlap_arr))
            overlap_frac = overlap_vox / float(target_overlap_arr.size) if target_overlap_arr.size > 0 else 0.0

            if overlap_vox == 0 or overlap_frac < 0.10:
                raise ValueError(
                    f"Target CT {target_path} has insufficient physical overlap ({overlap_frac:.2%}) "
                    f"with NCCT reference {ncct_path} for subject {subject_p0}"
                )

            is_target_aligned = (
                target_itk.GetSize() == ncct_itk.GetSize()
                and np.allclose(target_itk.GetSpacing(), ncct_itk.GetSpacing(), atol=1e-3)
                and np.allclose(target_itk.GetOrigin(), ncct_itk.GetOrigin(), atol=1e-2)
                and np.allclose(target_itk.GetDirection(), ncct_itk.GetDirection(), atol=1e-2)
            )
            if not is_target_aligned:
                resampler = sitk.ResampleImageFilter()
                resampler.SetReferenceImage(ncct_itk)
                resampler.SetInterpolator(sitk.sitkLinear)
                resampler.SetDefaultPixelValue(-1000.0)
                target_itk = resampler.Execute(target_itk)
                target_arr = sitk.GetArrayFromImage(target_itk).transpose(2, 1, 0).astype(np.float32)
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed aligning target CT for subject {subject_p0}: {e}")

        # 6. Load Mask volume and physically align to NCCT geometry
        try:
            mask_itk = sitk.ReadImage(str(mask_path))
        except Exception as e:
            raise RuntimeError(f"Corrupt or unreadable mask for subject {subject_p0}: {e}")

        # Check and align mask onto NCCT physical space
        is_mask_aligned = (
            mask_itk.GetSize() == ncct_itk.GetSize()
            and np.allclose(mask_itk.GetSpacing(), ncct_itk.GetSpacing(), atol=1e-3)
            and np.allclose(mask_itk.GetOrigin(), ncct_itk.GetOrigin(), atol=1e-2)
            and np.allclose(mask_itk.GetDirection(), ncct_itk.GetDirection(), atol=1e-2)
        )
        if not is_mask_aligned:
            resampler_mask = sitk.ResampleImageFilter()
            resampler_mask.SetReferenceImage(ncct_itk)
            resampler_mask.SetInterpolator(sitk.sitkNearestNeighbor)
            resampler_mask.SetDefaultPixelValue(0)
            mask_itk = resampler_mask.Execute(mask_itk)

        mask_arr = sitk.GetArrayFromImage(mask_itk).transpose(2, 1, 0)

        # Check physical overlap: reject physically disjoint masks (e.g. translated 1000mm)
        if np.count_nonzero(mask_arr) == 0:
            raise ValueError(f"Mask {mask_path} has zero physical overlap with NCCT {ncct_path} for subject {subject_p0}")

        if (mask_arr < 0).any():
            raise ValueError(f"Negative label values found in mask for subject {subject_p0}")

        mask_fname = mask_path.name
        is_full_body = mask_fname.endswith("_mask.nii.gz") and not mask_fname.endswith("_gi_mask.nii.gz")
        if is_full_body and self.totalseg_task is None:
            raise ValueError(f"Full body mask {mask_fname} for subject {subject_p0} requires version provenance (totalseg_task cannot be None)")

        # 7. Map mask labels to 5-class GI scheme (0=bg, 1=stomach, 2=duodenum, 3=small bowel, 4=colon)
        if self.totalseg_task == "total":
            mapped_mask = np.zeros_like(mask_arr, dtype=np.uint8)
            mapped_mask[mask_arr == 6] = 1
            mapped_mask[mask_arr == 19] = 2
            mapped_mask[mask_arr == 18] = 3
            mapped_mask[mask_arr == 20] = 4
        elif self.totalseg_task == "total_v1":
            mapped_mask = np.zeros_like(mask_arr, dtype=np.uint8)
            mapped_mask[mask_arr == 6] = 1
            mapped_mask[mask_arr == 56] = 2
            mapped_mask[mask_arr == 55] = 3
            mapped_mask[mask_arr == 57] = 4
        elif self.totalseg_task == "gi" or self.totalseg_task is None:
            mapped_mask = np.zeros_like(mask_arr, dtype=np.uint8)
            for organ_id in (1, 2, 3, 4):
                mapped_mask[mask_arr == organ_id] = organ_id
        else:
            raise ValueError(f"Unknown totalseg_task '{self.totalseg_task}' for subject {subject_p0}")

        if np.count_nonzero(mapped_mask) == 0:
            raise ValueError(f"No usable GI organs found in mask for subject {subject_p0}")

        # Squeeze leading singleton if 4D
        target_supp_arr = sitk.GetArrayFromImage(res_target_supp).transpose(2, 1, 0).astype(np.float32)
        if ncct_arr.ndim == 4 and ncct_arr.shape[0] == 1:
            ncct_arr = ncct_arr[0]
        if target_arr.ndim == 4 and target_arr.shape[0] == 1:
            target_arr = target_arr[0]
        if mapped_mask.ndim == 4 and mapped_mask.shape[0] == 1:
            mapped_mask = mapped_mask[0]
        if target_supp_arr.ndim == 4 and target_supp_arr.shape[0] == 1:
            target_supp_arr = target_supp_arr[0]

        # 8. Apply MONAI spatial transforms on shared NCCT reference grid
        data_dict = {
            "ncct": MetaTensor(torch.from_numpy(ncct_arr[None, ...]), affine=torch.from_numpy(ncct_nii.affine)),
            "target": MetaTensor(torch.from_numpy(target_arr[None, ...]), affine=torch.from_numpy(ncct_nii.affine)),
            "mask": MetaTensor(torch.from_numpy(mapped_mask[None, ...].astype(np.float32)), affine=torch.from_numpy(ncct_nii.affine)),
            "target_support": MetaTensor(torch.from_numpy(target_supp_arr[None, ...]), affine=torch.from_numpy(ncct_nii.affine)),
        }

        try:
            transformed = self.spatial_transform(data_dict)
            ncct_tensor = torch.as_tensor(transformed["ncct"])
            target_tensor = torch.as_tensor(transformed["target"])
            mask_tensor = torch.as_tensor(transformed["mask"]).round().to(torch.long)
            target_supp_tensor = torch.as_tensor(transformed["target_support"])

            if self.crop_mode == "foreground" and not torch.any(mask_tensor):
                raise ValueError("Foreground conditioning is empty after resampling and crop")

            # Verify target support in the actual cropped patch
            patch_total = target_supp_tensor.numel()
            patch_overlap_vox = int(torch.count_nonzero(target_supp_tensor > 0.5).item())
            patch_overlap_frac = patch_overlap_vox / float(patch_total) if patch_total > 0 else 0.0

            if patch_overlap_vox < patch_total or patch_overlap_frac < self.min_patch_overlap:
                raise ValueError(
                    f"Cropped target patch for subject {subject_p0} has partial/unsupported voxels "
                    f"({patch_overlap_frac:.2%} patch coverage, required: {self.min_patch_overlap:.2%}). "
                    f"Training requires full observed target support to guarantee encoder latent dependency integrity."
                )

            phase_lower = str(phase_target).lower()
            if any(k in phase_lower for k in ["early", "art"]) and "late" not in phase_lower:
                phase_id = 1  # early arterial
            elif "late" in phase_lower and "art" in phase_lower:
                phase_id = 2  # late arterial
            elif any(k in phase_lower for k in ["portal", "ven"]):
                phase_id = 3  # venous / portal venous
            elif "delay" in phase_lower:
                phase_id = 4  # delayed
            else:
                phase_id = 0  # noncontrast / default

            return {
                "ncct": ncct_tensor,
                "target": target_tensor,
                "mask": mask_tensor,
                "target_support": (target_supp_tensor > 0.5),
                "phase": phase_target,
                "phase_id": torch.tensor(phase_id, dtype=torch.long),
                "subject_id": subject_p0,
            }
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to transform sample for subject {subject_p0}: {e}")


if __name__ == '__main__':
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Smoke test for MultiphasePairedDataset")
    parser.add_argument("--csv", type=str, default="results/project10/manifests/registration_log.csv")
    parser.add_argument("--base_dir", type=str, default="/mnt/scratch/user/chrsong/mp-factory")
    parser.add_argument("--mask_dir", type=str, default="results/totalseg_masks")
    parser.add_argument("--totalseg_task", type=str, default="gi")
    args = parser.parse_args()
    
    log.info(f"Initialising MultiphasePairedDataset with CSV: {args.csv}")
    dataset = MultiphasePairedDataset(
        registration_csv=args.csv, 
        base_dir=args.base_dir,
        mask_dir=args.mask_dir,
        totalseg_task=args.totalseg_task,
    )
    log.info(f"Dataset length: {len(dataset)}")
