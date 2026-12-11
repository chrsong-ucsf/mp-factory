"""Validate one run and build a private, reproducible research report."""
import csv
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage(records, ids, methods, key="method"):
    expected = {(pair, method) for pair in ids for method in methods}
    actual = {(r["pair_id"], r[key]) for r in records}
    require(expected and actual == expected and len(records) == len(expected),
            f"Missing, duplicate or unexpected {key} rows")


def validate(run, qa, ev, config):
    parts = qa["splits"]
    ids = parts["test"]["pair_ids"]
    patients = [p for part in parts.values() for p in part["patient_ids"]]
    pairs = [p for part in parts.values() for p in part["pair_ids"]]
    require(len(patients) == len(set(patients)) and len(pairs) == len(set(pairs))
            and len(pairs) == qa["scored_count"]
            and len(pairs) + len(qa["excluded_pair_ids"]) == qa["input_count"], "Split conflict")
    require(ev["split"] == "test" and ev["n_pairs"] == len(ids)
            and ev["n_patients"] == len(parts["test"]["patient_ids"])
            and ev["checkpoint_sha256"] == digest(run / "train/best_residual_composite.pt")
            and ev["provenance"]["splits_sha256"] == digest(run / "audited_splits.json"),
            "Checkpoint or split mismatch")
    methods = {"ncct", "phase_shift", "residual"}
    if config["diffusion"]:
        methods.add("diffusion")
    require(set(ev["methods"]) == methods, "Unexpected methods")
    records = rows(run / "evaluation/metrics.csv")
    coverage(records, ids, methods)
    frozen = {r["pair_id"]: r for r in rows(run / "registration_log_audited.csv")}
    require(set(frozen) == set(pairs), "Manifest changed")
    for r in records:
        ref = frozen[r["pair_id"]]
        require(r["patient_id"] == ref["patient_id"] and r["phase"] == ref["phase_target"]
                and all(math.isfinite(float(r[k])) for k in
                        ("tissue_mae_hu", "enhancement_bias_abs_hu", "ssim", "psnr_db")),
                "Invalid pair identity or metrics")
    pred = run / "evaluation/predictions"
    suffix = "_synthetic_contrast.nii.gz"
    files = sorted(pred.glob("*" + suffix))
    names = [p.name.removesuffix(suffix) for p in files]
    require(set(names) == set(ids) and ev["prediction_sha256"] ==
            {name: digest(path) for name, path in zip(names, files)}, "Prediction drift")
    stress = rows(run / "stress.csv")
    coverage(stress, names[:50], {"Baseline", "HU_Shift_-50", "HU_Shift_-20",
             "HU_Shift_+20", "HU_Shift_+50", "Noise_Low_15HU", "Noise_High_30HU",
             "Combined_Stress"}, "condition")
    valid = [r for r in stress if int(r["eligible_organs_count"]) > 0]
    require(valid and all(0 <= float(r["mean_retention_dice"]) <= 1 for r in valid),
            "No usable perturbation results or invalid Dice")
    return len(valid), len(stress)


def fmt(value):
    return "NA" if value is None else f"{value:.3f}"


def main(run):
    config = read(run / "config.json")
    qa = read(run / "audited_splits.json")
    ev = read(run / "evaluation/summary.json")
    p9 = read(run / "p9/summary.json")
    tumors = read(run / "tumors/summary.json")
    valid, total = validate(run, qa, ev, config)
    suite = ET.parse(run / "tests.xml")
    cases = suite.findall(".//testcase")
    skipped = len(suite.findall(".//skipped"))
    require(len(cases) > skipped and not suite.findall(".//failure") and not suite.findall(".//error"),
            "Regression suite did not pass")
    require(tumors["verified"] == tumors["manifest_rows"] == len(rows(run / "tumors/lesions.csv"))
            and tumors["verified"] > 0 and not tumors["failures"]
            and tumors["synthetic_controls"]["all_passed"], "Incomplete tumor audit")
    require(p9["status"] == "complete" and p9["direct"] and
            len(rows(run / "p9/matched.csv")) == p9["n_scans"] * 7, "Incomplete JHU benchmark")
    lines = [
        "# MultiPhase-GI research closeout", "",
        f"Run `{run.name}` at `{config['commit']}`. Regression tests passed with {skipped} skipped out of {len(cases)}.",
        "", "## Project 9A", "",
        f"Matched JHU development cohort of {p9['n_scans']} scans from {p9['n_patients']} patients. "
        f"{len(p9['exclusions'])} scans excluded. Training overlap may exist. See p9/cohort.json.",
        "", "| Annotation | Model | Patients | Mean Dice | Small bowel Dice |",
        "|---|---|---:|---:|---:|"]
    for group in ("direct", "propagated"):
        for model, r in p9[group].items():
            lines.append(f"| {group} | {model} | {r['n_patients']} | {fmt(r['mean_dice'])} | "
                         f"{fmt(r['organ_dice']['small_bowel'])} |")
    lines += ["", "## Project 10", "",
              f"QA retained {qa['scored_count']} of {qa['input_count']} pairs. "
              f"The residual test set contains {ev['n_pairs']} pairs from {ev['n_patients']} patients. "
              "Prior experiments may have used these patients. Dice measures frozen segmenter agreement.",
              "", "| Phase | Method | Tissue MAE (HU) | Absolute enhancement bias (HU) | SSIM | PSNR (dB) | Dice |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for phase, methods in ev["by_phase"].items():
        for method, scores in methods.items():
            values = [fmt(scores[k]["mean"]) for k in ("tissue_mae_hu", "enhancement_bias_abs_hu",
                                                       "ssim", "psnr_db", "segmentation_dice")]
            lines.append(f"| {phase} | {method} | " + " | ".join(values) + " |")
    lines += ["", "Patient-level intervals and paired differences are in p9/summary.json and evaluation/summary.json.",
              f"Stress testing yielded {valid} evaluable rows out of {total} on the first 50 or fewer residual crops.",
              "", "## Procedural lesions", "",
              f"Verified {tumors['verified']} saved lesions against host masks and phase volumes. "
              "Directional compliance measures programmed enhancement behavior. Clinical realism remains untested.",
              "", "| Subtype | Lesions | Directional compliance |", "|---|---:|---:|"]
    for kind, result in tumors["subtypes"].items():
        lines.append(f"| {kind} | {result['n']} | {fmt(result['directional_compliance'])} |")
    lines += ["", "This run covers the frozen research cohort only. It does not certify the historical production inventory.",
              "Keep the run directory private. It includes patient-level files."]
    (run / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    outputs = {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob("*"))
               if p.is_file() and p.relative_to(run).parts[0] != "logs"
               and not p.relative_to(run).parts[0].startswith("partial-") and p.name != "release.json"}
    (run / "release.json").write_text(json.dumps({"commit": config["commit"],
        "scope": "research_closeout", "sha256": outputs}, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
