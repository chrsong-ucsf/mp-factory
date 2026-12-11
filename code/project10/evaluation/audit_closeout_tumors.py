"""Recompute lesion metrics from every saved mask and phase in a master manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from project10.kinetics.generate_multiphase_tumors import find_and_extract_host_parenchyma
from project10.evaluation.verify_tumor_kinetic_controllability import (
    SUPPORTED_TUMOR_TYPES, check_subtype_compliance, run_dynamic_containment_suite,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(row, root, dirs):
    name = row["Mask_File"]
    kind = row["Tumor_Type"]
    organ = "pancreas" if kind == "pdac" else "liver"
    subject = row["Subject_ID"]
    if (kind not in SUPPORTED_TUMOR_TYPES or row["Organ"] != organ
            or not subject or subject != row["Pair_ID"].split("--")[0]
            or Path(name).name != name or name != f"{row['Pair_ID']}_{kind}_mask.nii.gz"):
        raise ValueError("Invalid mask identity or organ")
    path = root / name
    image = nib.load(path)
    mask = np.asarray(image.dataobj)
    if mask.ndim != 3 or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("Expected nonempty 3D binary mask")
    lesion = mask.astype(bool)
    count = int(lesion.sum())
    cc = count * abs(np.linalg.det(image.affine[:3, :3])) / 1000
    if not np.isfinite(cc) or cc <= 0 or count != int(row["Tumor_Voxels"]):
        raise ValueError("Invalid lesion volume or voxel count")
    host, source = find_and_extract_host_parenchyma(
        subject, dirs, mask, str(path), organ, "total", 200)
    if not source or np.any(lesion & ~host):
        raise ValueError("Missing host or lesion extends outside host")
    result = dict(Mask_File=name, Tumor_Type=kind, Tumor_Volume_cc=cc,
                  volume_delta_cc=cc - float(row["Tumor_Volume_cc"]),
                  host=source, host_sha256=digest(Path(source)), mask_sha256=digest(path))
    for phase in ("ncct", "arterial", "venous"):
        volume = root / name.replace("_mask.nii.gz", f"_{phase}.nii.gz")
        ct = nib.load(volume)
        if ct.shape != image.shape or not np.allclose(ct.affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{phase} geometry mismatch")
        arr = np.asarray(ct.dataobj)
        if not np.isfinite(arr).all():
            raise ValueError(f"{phase} invalid HU")
        key = phase.capitalize() + "_Mean_HU"
        result[key] = float(arr[lesion].mean())
        # Producer records floating-point means before saving int16 images.
        if not abs(result[key] - float(row[key])) <= 1.001:
            raise ValueError(f"{phase} mean differs from manifest")
        result[phase + "_sha256"] = digest(volume)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tumors-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mask-dirs", nargs="+", type=Path, default=[
        Path("results/totalseg_gi_masks"), Path("results/totalseg_gi_masks_bdmap"),
        Path("results/totalseg_masks")])
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with (args.tumors_dir / "tumor_manifest_master.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["Mask_File"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate tumor manifest")
    measured, failures = [], []
    for row in rows:
        try:
            measured.append(audit(row, args.tumors_dir, args.mask_dirs))
        except Exception as exc:
            failures.append({"mask": row["Mask_File"], "error": str(exc)})
    frame = pd.DataFrame(measured)
    frame.to_csv(out / "lesions.csv", index=False)
    subtypes = {}
    if measured:
        for kind, group in frame.groupby("Tumor_Type"):
            subtypes[kind] = {"n": len(group), "directional_compliance": float(
                check_subtype_compliance(group, kind).mean())}
    physics = run_dynamic_containment_suite()
    summary = {"manifest_rows": len(rows), "verified": len(measured),
               "failures": failures, "subtypes": subtypes, "synthetic_controls": physics}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    if failures or not physics["all_passed"] or set(subtypes) != set(SUPPORTED_TUMOR_TYPES):
        raise RuntimeError(f"Tumor audit failed. See {out}/summary.json")


if __name__ == "__main__":
    main()
