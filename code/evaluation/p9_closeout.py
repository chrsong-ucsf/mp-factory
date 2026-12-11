"""Produce a matched JHU development comparison from four frozen Fold 0 checkpoints.

Run from the repository root within a GPU Slurm allocation. Historical benchmark
CSVs are reconciled as inventories only. All JHU student predictions are fresh.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "MedNeXt": "mednext_models/fold_0/best_mednext_gi.pt",
    "Swin-UNETR": "swin_unetr_models/fold_0/best_swin_unetr_gi.pt",
    "MedNeXt_Phase2": "mednext_phase2/fold_0/best_mednext_phase2.pt",
    "Swin-UNETR_Phase2": "swin_unetr_phase2/fold_0/best_swin_unetr_phase2.pt",
}
TEACHER = "TotalSegmentator"
ORGANS = ("stomach", "duodenum", "small_bowel", "colon")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def patient(scan, mapping):
    key = str(scan).strip().replace("PATIENT_BDMAP_P", "PATIENT_")
    parts = key.split("_")
    if len(parts) >= 2 and parts[0] in ("CV", "CancerVerse", "BDMAP"):
        key = "_".join(parts[:2])
    return mapping.get(key, key)


def inventory(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {r["subject_id"].strip() for r in rows}
    if not ids or "" in ids or len(ids) != len(rows):
        raise ValueError(f"Empty, blank or duplicate subject IDs in {path}")
    return ids, {"sha256": sha(path), "count": len(ids),
                 "status": dict(Counter(r.get("status", "unrecorded") for r in rows)),
                 "triage": dict(Counter(r.get("triage_category", "unrecorded") for r in rows))}


def overlap(checkpoint, mapping, benchmark, selected):
    digest = sha(checkpoint)
    result = {"checkpoint": str(checkpoint), "sha256": digest, "status": "unknown"}
    for name in ("train_manifest.json", "fold_0_manifest.json"):
        path = checkpoint.parent / name
        if not path.exists():
            continue
        manifest = json.loads(path.read_text())
        result.update(manifest=str(path), manifest_sha256=sha(path))
        if manifest.get("checkpoint_sha256") != digest or manifest.get("fold") != 0:
            result["status"] = "unverified_manifest"
            continue
        scans = manifest.get("train_scans") or manifest.get("train_cases")
        if not isinstance(scans, list) or not scans or any(not isinstance(s, str) or not s.strip() for s in scans):
            result["status"] = "incomplete_training_ids"
            continue
        train = {patient(s, mapping) for s in scans + manifest.get("train_patients", [])}
        val = {patient(s, mapping) for s in manifest.get("val_scans", []) + manifest.get("val_patients", [])}
        result.update(status="checkpoint_matched", train_validation_overlap=sorted(train & val),
                      benchmark_train_overlap=sorted(s for s in benchmark if patient(s, mapping) in train),
                      jhu_train_overlap=sorted(s for s in selected if patient(s, mapping) in train),
                      jhu_validation_overlap=sorted(s for s in selected if patient(s, mapping) in val))
        break
    return result


def reconcile(results, mapping, selected):
    records = {}
    cohorts = []
    for stem in ("ensemble_audit_summary", "ensemble_phase2_audit_summary", "model_comparison_phase2"):
        ids, records[stem] = inventory(results / f"{stem}.csv")
        cohorts.append(ids)
    initial, phase2, benchmark = cohorts
    records.update(initial_only=sorted(initial - phase2), phase2_only=sorted(phase2 - initial),
                   benchmark_outside_phase2=sorted(benchmark - phase2),
                   phase2_outside_benchmark=sorted(phase2 - benchmark))
    records["training_overlap"] = {
        model: overlap(results / path, mapping, benchmark, selected)
        for model, path in CHECKPOINTS.items()
    }
    return records


def interval(values):
    """Paired resampling unit is a patient, including all their eligible scans."""
    if len(values) < 2:
        return None
    rng = random.Random(42)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(rows, subjects, models):
    expected = {(sid, name) for sid in subjects for name in models}
    if len(rows) != len(expected) or {(r["subject_id"], r["model_name"]) for r in rows} != expected:
        raise ValueError("Missing, duplicate or unexpected JHU evaluation rows")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        values = [float(row[f"{organ}_dice"]) for organ in ORGANS]
        if not all(0 <= value <= 1 for value in values) or not math.isclose(
                mean(values), float(row["mean_dice"]), abs_tol=1e-6):
            raise ValueError(f"Invalid or incomplete Dice metrics for {row['subject_id']}")
        grouped[row["model_name"]][row["patient_id"]].append(row)
    if not rows:
        return {}
    patients = sorted(grouped[TEACHER])
    scores = {}
    for model in models:
        means = {p: mean(float(r["mean_dice"]) for r in grouped[model][p]) for p in patients}
        scores[model] = {
            "n_patients": len(patients), "n_scans": len(subjects), "mean_dice": mean(means.values()),
            "patient_dice": means, "ci95": interval(list(means.values())),
            "organ_dice": {o: mean(mean(float(r[f"{o}_dice"]) for r in grouped[model][p])
                                   for p in patients) for o in ORGANS},
            "zero_small_bowel_scans": sorted(r["subject_id"] for p in patients for r in grouped[model][p]
                                             if float(r["small_bowel_dice"]) == 0),
        }
    for model in models:
        comparisons = [TEACHER] if model != TEACHER else []
        if model.endswith("_Phase2"):
            comparisons.append(model.removesuffix("_Phase2"))
        scores[model]["paired_differences"] = {}
        for baseline in comparisons:
            delta = [scores[model]["patient_dice"][p] - scores[baseline]["patient_dice"][p] for p in patients]
            scores[model]["paired_differences"][baseline] = {"mean": mean(delta), "ci95": interval(delta)}
    return scores


def predict(cts, folders, results, predict_jhu, ensemble):
    import torch
    from nnunet_mednext import create_mednext_v1
    from monai.networks.nets import SwinUNETR

    device = torch.device("cuda")
    for suffix in ("", "_Phase2"):
        names = ["MedNeXt" + suffix, "Swin-UNETR" + suffix]
        for name in names:
            if name.startswith("MedNeXt"):
                model = create_mednext_v1(num_input_channels=1, num_classes=5, model_id="B",
                                          kernel_size=3, deep_supervision=False)
            else:
                model = SwinUNETR(in_channels=1, out_channels=5, feature_size=48,
                                  use_checkpoint=True, spatial_dims=3)
            model.load_state_dict(predict_jhu._load_clean_state_dict(str(results / CHECKPOINTS[name]), device))
            predict_jhu._run_model_on_cts(model.to(device).eval(), name, cts, str(folders[name]),
                                          device, (96, 96, 96), 2, 0.5, True)
            del model
            torch.cuda.empty_cache()
        for sid in cts:
            files = [str(folders[TEACHER] / f"{sid}_gi_mask.nii.gz")]
            files.extend(str(folders[m] / f"{sid}_gi_seg.nii.gz") for m in names)
            result = ensemble.evaluate_subject(sid, files, [TEACHER] + names,
                                               str(folders["EnsembleConsensus" + suffix]))
            if result["status"] != "SUCCESS":
                raise RuntimeError(f"Consensus failed on {sid}: {result['status']}")


def exact_inputs(out, folders, subjects):
    """Expose only masks to the legacy evaluator, excluding support and uncertainty files."""
    directories = []
    for name, source in folders.items():
        target = out / "evaluation_inputs" / name
        target.mkdir(parents=True)
        directories.append(str(target))
        suffix = "_gi_mask" if name == TEACHER else "_gi_seg"
        if name.startswith("Ensemble"):
            suffix = "_consensus"
        for sid in subjects:
            filename = f"{sid}{suffix}.nii.gz"
            (target / filename).symlink_to((source / filename).resolve(strict=True))
    return directories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--jhu-dir", type=Path, default=ROOT / "JHU_data_radiologist_corrected")
    parser.add_argument("--ct-dirs", nargs="+")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "code"))
    from prediction import predict_jhu_cohort as predictor
    from evaluation import evaluate_jhu_radiologist_gpu as evaluator
    from evaluation import evaluate_multi_model_ensemble as ensemble
    import nibabel as nib
    import numpy as np
    import nrrd
    from evaluation.schema_mapping import check_physical_overlap

    out = args.out_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use a fresh P9 output directory: {out}")
    ct_dirs = args.ct_dirs or [str(ROOT / "CancerVerse_dbox"), "/mnt/scratch/user/chrsong/CancerVerse_data",
                               str(args.jhu_dir / "cts"), str(args.jhu_dir)]
    available, _ = predictor.discover_jhu_cts(ct_dirs)
    mapping = evaluator.JHU_SCAN_TO_PATIENT_MAP
    models = [TEACHER, *CHECKPOINTS, "EnsembleConsensus", "EnsembleConsensus_Phase2"]
    folders = {m: out / "predictions" / m for m in models}
    for folder in folders.values():
        folder.mkdir(parents=True)
    cts, exclusions, inputs = {}, {}, {}
    for sid, filename in evaluator.PROPAGATION_MAP.items():
        gt = args.jhu_dir / filename
        ts = predictor.find_totalseg_mask(str(args.results / "totalseg_gi_masks_bdmap"), sid)
        missing = [label for label, ok in (("CT", sid in available), ("annotation", gt.is_file()),
                                           ("TotalSegmentator", ts)) if not ok]
        if missing:
            exclusions[sid] = missing
            continue
        header = nrrd.read_header(str(gt))
        labels = {int(header[k]): header[k.replace("_LabelValue", "_Name")].lower()
                  for k in header if k.endswith("_LabelValue")}
        expected = {2: "stomach", 3: "duodenum", 4: "intestine", 5: "colon"}
        if any(labels.get(i) != name for i, name in expected.items()) or labels.get(6, "rectum") != "rectum":
            raise ValueError(f"Unexpected reference labels for {gt}")
        ct, teacher = nib.load(available[sid]), nib.load(ts)
        if len(ct.shape) != 3 or teacher.shape != ct.shape or not np.allclose(
                teacher.affine, ct.affine, atol=1e-3, rtol=0):
            raise ValueError(f"TotalSegmentator mask not on native CT grid for {sid}")
        values = np.asanyarray(ct.dataobj)
        if not np.isfinite(values).all() or values.min() >= -175 or values.max() <= 0:
            raise ValueError(f"Expected raw CT in HU for {sid}")
        del values
        if header["space"] != "left-posterior-superior":
            raise ValueError(f"Expected LPS geometry for {gt}")
        affine = np.eye(4)
        affine[:3, :3] = np.asarray(header["space directions"]).T
        affine[:3, 3] = header["space origin"]
        affine = np.diag([-1, -1, 1, 1]) @ affine
        if not check_physical_overlap(ct.shape, ct.affine, header["sizes"], affine):
            raise ValueError(f"Disjoint reference grid for {sid}")
        raw = np.unique(np.asanyarray(teacher.dataobj))
        if not np.isin(raw, [6, 18, 19, 20]).any() or not np.isin(raw, np.arange(118)).all():
            raise ValueError(f"Expected raw TotalSegmentator total v2 mask for {sid}")
        (folders[TEACHER] / f"{sid}_gi_mask.nii.gz").symlink_to(Path(ts).resolve())
        cts[sid] = available[sid]
        inputs[sid] = {"patient": mapping[sid], "annotation": "direct" if filename == f"{sid}.seg.nrrd"
                       else "propagated", "ct": cts[sid], "ct_sha256": sha(cts[sid]),
                       "reference": str(gt), "reference_sha256": sha(gt), "teacher_sha256": sha(ts)}
    cohort = reconcile(args.results, mapping, cts)
    dump(out / "cohort.json", {**cohort, "inputs": inputs, "exclusions": exclusions})
    if not any(x["annotation"] == "direct" for x in inputs.values()) or (args.require_all and exclusions):
        raise ValueError("Insufficient JHU cases. See cohort.json")
    predict(cts, folders, args.results, predictor, ensemble)
    evaluator.run_gpu_evaluation(str(args.jhu_dir), exact_inputs(out, folders, cts),
                                 models, str(out / "metrics.csv"))
    with (out / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        sid = r["subject_id"]
        if r["patient_id"] != mapping[sid] or r["source_nrrd"] != evaluator.PROPAGATION_MAP[sid]:
            raise ValueError(f"Incorrect patient or reference for {sid}")
        r["annotation"] = inputs[sid]["annotation"]
        pred_path = folders[r["model_name"]] / r["pred_path"]
        r["prediction_sha256"] = sha(pred_path)
        bowel_label = 18 if r["model_name"] == TEACHER else 3
        r["native_small_bowel_voxels"] = int(np.count_nonzero(np.asanyarray(nib.load(pred_path).dataobj) == bowel_label))
        if r["model_name"] == TEACHER and r["prediction_sha256"] != inputs[sid]["teacher_sha256"]:
            raise ValueError(f"Teacher mask changed during inference for {sid}")
    summary = {"status": "complete", "analysis": "development", "n_scans": len(cts),
               "n_patients": len({mapping[sid] for sid in cts}), "exclusions": exclusions,
               "training_overlap": cohort["training_overlap"]}
    for category in ("direct", "propagated"):
        summary[category] = summarize([r for r in rows if r["annotation"] == category],
                                      [s for s in inputs if inputs[s]["annotation"] == category], models)
    with (out / "matched.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for sid, info in inputs.items():
        if sha(info["ct"]) != info["ct_sha256"] or sha(info["reference"]) != info["reference_sha256"]:
            raise ValueError(f"JHU input changed during inference for {sid}")
    for model, record in cohort["training_overlap"].items():
        if sha(args.results / CHECKPOINTS[model]) != record["sha256"]:
            raise ValueError(f"Checkpoint changed during inference: {model}")
    dump(out / "summary.json", summary)


if __name__ == "__main__":
    main()
