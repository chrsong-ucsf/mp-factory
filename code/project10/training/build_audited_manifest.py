#!/usr/bin/env python3
"""Audit every registration with the actual training loader and freeze residual inputs.

Run from the repository root under Slurm. The source CSV is never modified.
A split identifies patients withheld from this residual run only. Earlier
diffusion, segmentation or exploratory experiments may have used those patients.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def input_paths(row, mask_dir):
    """Mirror MultiphasePairedDataset priorities, requiring genuine warped support."""
    subject = row["subject_p0"]
    source = Path("CancerVerse/CancerVerse") / subject / "ct.nii.gz"
    if not source.exists():
        source = Path("CancerVerse_dbox") / subject / "ct.nii.gz"
    target = Path(row["out_reg_path"].strip())
    if not target.name.endswith(".nii.gz"):
        raise ValueError("Missing registered .nii.gz path")
    support = target.with_name(target.name[:-7] + "_support.nii.gz")
    mask = next((p for p in (Path(mask_dir) / f"{subject}{suffix}"
                              for suffix in ("_gi_mask.nii.gz", "_mask.nii.gz", ".nii.gz"))
                 if p.exists()), None)
    if mask is None:
        raise FileNotFoundError(f"No mask for {subject}")
    return {name: str(path.resolve(strict=True)) for name, path in
            (("source", source), ("target", target), ("support", support), ("mask", mask))}


def verify_audited_inputs(manifest, splits, mask_dir, totalseg_task):
    """Detect input replacement and changes in path resolution before consuming a run."""
    report = json.loads(Path(splits).read_text())
    if (report["manifest_sha256"] != digest(manifest)
            or report["mask_dir"] != str(Path(mask_dir).resolve())
            or report["totalseg_task"] != totalseg_task):
        raise ValueError("Manifest or mask configuration differs from frozen QA")
    with Path(manifest).open(newline="") as stream:
        paths = {r["pair_id"]: input_paths(r, mask_dir) for r in csv.DictReader(stream)}
    if not paths or paths != report["pair_files"]:
        raise ValueError("Resolved inputs differ from frozen QA")
    for path in sorted({p for pair in paths.values() for p in pair.values()}):
        if digest(path) != report["files"][path]:
            raise ValueError(f"Frozen input changed: {path}")


def partition(rows):
    """Keep the historical validation bucket, reserve a second bucket for test."""
    buckets = {"train": [], "validation": [], "test": []}
    for row in rows:
        patient = row["patient_id"]
        value = int(hashlib.md5(f"stage1_val::42::{patient}".encode()).hexdigest(), 16) % 10000
        part = "validation" if value < 1000 else "test" if value < 2000 else "train"
        buckets[part].append(row)
    splits = {}
    for name, subset in buckets.items():
        phases = Counter(r["phase_target"] for r in subset)
        splits[name] = {
            "pair_ids": sorted(r["pair_id"] for r in subset),
            "patient_ids": sorted({r["patient_id"] for r in subset}),
            "phase_counts": dict(phases),
            "phase_patient_counts": {
                phase: len({r["patient_id"] for r in subset if r["phase_target"] == phase})
                for phase in phases
            },
        }
    return splits


def validate_rows(rows):
    if not rows or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate pair IDs")
    for row in rows:
        for field in ("pair_id", "patient_id"):
            value = row[field]
            if not value or value.strip() != value or value.lower() in {"na", "nan", "none", "null"}:
                raise ValueError(f"Invalid {field} in {row['pair_id']}")
        if None in row or None in row.values():
            raise ValueError(f"Malformed registration row {row['pair_id']}")


def check_identity(rows, paths, hashes):
    owners = {}
    pairs = set()
    for row in rows:
        pair = paths[row["pair_id"]]
        source, target = (hashes[pair[k]] for k in ("source", "target"))
        if (source, target) in pairs:
            raise ValueError(f"Duplicate CT pair: {row['pair_id']}")
        pairs.add((source, target))
        for key in (source, target, row["subject_p0"].strip(), row["subject_target"].strip()):
            if owners.setdefault(key, row["patient_id"]) != row["patient_id"]:
                raise ValueError(f"Conflicting patient ownership for {key}")


def audit_crop(batch):
    import numpy as np

    mask = batch["mask"].numpy()
    support = batch["target_support"].numpy()
    if not support.all() or not np.isin(mask, range(5)).all() or not mask.any():
        raise ValueError("Missing crop support or unusable GI conditioning")
    if int(batch["phase_id"]) not in (1, 2, 3, 4):
        raise ValueError("Unknown contrast phase")
    stats = {"gi_voxels": int(np.count_nonzero(mask)), "phase_id": int(batch["phase_id"])}
    for name in ("ncct", "target"):
        hu = batch[name].numpy() * 2000
        tissue = (hu > -175) & (hu < 250)
        if not np.isfinite(hu).all() or not tissue.any() or hu.min() == hu.max():
            raise ValueError(f"Invalid or empty soft-tissue {name} crop")
        stats[name + "_soft_tissue_voxels"] = int(tissue.sum())
    return stats


def check_pair(row, paths, task):
    import nibabel as nib
    import numpy as np

    if not row["subject_target"].strip() or row["subject_target"].strip() == row["subject_p0"].strip():
        raise ValueError("Missing or identical target subject")
    for key in ("min_jacobian", "pct_folding"):
        if row.get(key, "").strip():
            v = float(row[key])
            if not math.isfinite(v) or (v <= 0 if key == "min_jacobian" else v != 0):
                raise ValueError("Invalid deformation QA: " + key)
    source = nib.load(paths["source"])
    for key in ("target", "support"):
        image = nib.load(paths[key])
        if image.shape != source.shape or not np.allclose(image.affine, source.affine, rtol=0, atol=1e-3):
            raise ValueError(f"Registered {key} grid differs from source")
        if key == "support" and not np.isin(np.asanyarray(image.dataobj), (0, 1)).all():
            raise ValueError("Non-binary registered support")
    mask = np.asanyarray(nib.load(paths["mask"]).dataobj)
    if (not np.isfinite(mask).all() or np.any(mask != np.floor(mask)) or mask.min() < 0
            or (task == "gi" and mask.max() > 4)):
        raise ValueError("Invalid raw mask labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default="results/project10/manifests/registration_log.csv")
    parser.add_argument("--out-manifest", type=Path, default="results/project10/manifests/registration_log_audited.csv")
    parser.add_argument("--out-splits", type=Path, default="results/project10/manifests/audited_splits.json")
    parser.add_argument("--mask-dir", type=Path, default="results/totalseg_gi_masks")
    parser.add_argument("--totalseg-task", choices=["gi", "total", "total_v1"], default="total")
    args = parser.parse_args()
    outputs = [args.out_manifest, args.out_splits]
    if len({p.resolve() for p in [args.manifest, *outputs]}) != 3 or any(p.exists() for p in outputs):
        raise FileExistsError("Specify distinct, unused output paths for a new audit")
    for p in outputs:
        p.parent.mkdir(parents=True, exist_ok=True)
    original_hash = digest(args.manifest)
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    validate_rows(rows)

    from nibabel.filebasedimages import ImageFileError
    from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset

    dataset = MultiphasePairedDataset(
        registration_csv=args.manifest, base_dir=".", mask_dir=args.mask_dir,
        totalseg_task=args.totalseg_task)
    # The loader filters registration failures before indexing.
    indices = {str(pair): i for i, pair in enumerate(dataset.df["pair_id"])}
    if len(indices) != len(dataset) or not set(indices) <= {r["pair_id"] for r in rows}:
        raise ValueError("Loader changed pair identifiers")
    scored, excluded, stats, files, pair_files = [], {}, {}, {}, {}
    for number, row in enumerate(rows, start=1):
        pair = row["pair_id"]
        if pair not in indices:
            excluded[pair] = "Registration status: " + row["status"]
            continue
        index = indices[pair]
        if str(dataset.df.iloc[index]["patient_id"]) != row["patient_id"]:
            raise ValueError(f"Loader changed patient identifier on {pair}")
        try:
            paths = input_paths(row, args.mask_dir)
            check_pair(row, paths, args.totalseg_task)
            hashes = {p: files[p] if p in files else digest(p) for p in paths.values()}
            if hashes[paths["source"]] == hashes[paths["target"]]:
                raise ValueError("Source and target CT files identical")
            stats[pair] = audit_crop(dataset[index])
        except (ValueError, RuntimeError, OSError, ImageFileError, EOFError) as exc:
            excluded[pair] = f"{type(exc).__name__}: {exc}"
            print(f"Excluded {pair}: {excluded[pair]}", flush=True)
            continue
        pair_files[pair] = paths
        files.update(hashes)
        scored.append(dict(row, audit_status="scored", exclusion_reason=""))
        print(f"QA passed {pair} ({number}/{len(rows)})", flush=True)
    if digest(args.manifest) != original_hash:
        raise ValueError("Source manifest changed during audit")
    check_identity(scored, pair_files, files)
    splits = partition(scored)
    report = {
        "method": "stage1_val::42 MD5 modulo 10000, validation [0,1000), test [1000,2000), train otherwise",
        "scope": "Held out from this residual run only. Prior models may have seen test patients.",
        "input_manifest": str(args.manifest.resolve()), "input_sha256": original_hash,
        "mask_dir": str(args.mask_dir.resolve()), "totalseg_task": args.totalseg_task,
        "input_count": len(rows), "scored_count": len(scored), "excluded_pair_ids": sorted(excluded),
        "exclusion_reasons": excluded, "crop_stats": stats, "splits": splits,
        "files": files, "pair_files": pair_files,
    }
    if any(not part["pair_ids"] for part in splits.values()) or not any(
            stats[p]["phase_id"] == 3 for p in splits["validation"]["pair_ids"]):
        with args.out_splits.with_suffix(".failed.json").open("x") as f:
            json.dump(report, f, indent=2)
        raise ValueError("Require nonempty train/validation/test and venous validation. See failed QA report.")
    with args.out_manifest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scored[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scored)
    report["manifest_sha256"] = digest(args.out_manifest)
    with args.out_splits.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"Audited {len(rows)} pairs, included {len(scored)}, excluded {len(excluded)}")


if __name__ == "__main__":
    main()
