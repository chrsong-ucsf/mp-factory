#!/usr/bin/env python3
"""Build the Project 10 development split from recorded input audit results."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/project10/manifests/registration_log.csv")
    parser.add_argument("--audit-report", default="results/project10/diagnostics/input_audit/3522916/report.json")
    parser.add_argument("--out-manifest", default="results/project10/manifests/registration_log_audited.csv")
    parser.add_argument("--out-splits", default="results/project10/manifests/audited_splits.json")
    args = parser.parse_args()
    with open(args.manifest, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest is empty or contains duplicate pair IDs")
    audited = json.loads(Path(args.audit_report).read_text())
    excluded = {}
    for record in audited:
        if record["volume"] == "source_crop" and record["soft_tissue_voxels"] == 0:
            excluded[record["pair_id"]] = "source crop has zero soft-tissue voxels; source CT intensity corruption"
    if not set(excluded).issubset({r["pair_id"] for r in rows}):
        raise ValueError("Audit report contains pairs absent from manifest")
    split_pairs = defaultdict(list)
    split_patients = defaultdict(set)
    phase_counts = defaultdict(Counter)
    phase_patients = defaultdict(lambda: defaultdict(set))
    for row in rows:
        patient = row["patient_id"].strip()
        if not patient:
            raise ValueError(f"Missing patient ID for {row['pair_id']}")
        reason = excluded.get(row["pair_id"], "")
        row["audit_status"] = "excluded" if reason else "scored"
        row["exclusion_reason"] = reason
        if reason:
            continue
        value = int(hashlib.md5(f"stage1_val::42::{patient}".encode()).hexdigest(), 16) % 10000
        split = "validation" if value < 1000 else "train"
        split_pairs[split].append(row["pair_id"])
        split_patients[split].add(patient)
        phase_counts[split][row["phase_target"]] += 1
        phase_patients[split][row["phase_target"]].add(patient)
    if split_patients["train"] & split_patients["validation"]:
        raise ValueError("Patient leakage across splits")
    output = Path(args.out_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    splits = {
        "method": "Stage 2 patient hash stage1_val::42, validation below 1000/10000",
        "audit_scope": "Three recorded input-audit cases; other cases retained pending full input QA",
        "splits": {
            name: {"pair_ids": sorted(split_pairs[name]), "patient_ids": sorted(split_patients[name]),
                   "phase_counts": dict(phase_counts[name]),
                   "phase_patient_counts": {k: len(v) for k, v in phase_patients[name].items()}}
            for name in ("train", "validation")
        },
        "arterial_validation": "exploratory" if len(set().union(*(v for k, v in phase_patients["validation"].items() if "arterial" in k.lower()))) <= 1 else "multiple_patients",
        "excluded_pair_ids": sorted(excluded),
    }
    Path(args.out_splits).write_text(json.dumps(splits, indent=2) + "\n")
    print(f"Wrote {len(rows)} pairs, excluded {len(excluded)}")


if __name__ == "__main__":
    main()
