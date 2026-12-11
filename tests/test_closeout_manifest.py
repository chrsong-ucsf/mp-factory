"""P10 closeout controls for cohort separation, QA accounting and replay."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from code.project10.training import build_audited_manifest as qa


def test_partition_groups_phases_and_is_order_invariant():
    rows = [{"patient_id": patient, "pair_id": f"{patient}_{phase}", "phase_target": phase}
            for patient in ("P0", "P1", "P8") for phase in ("arterial", "portal")]
    groups = qa.partition(rows)
    assert groups == qa.partition(reversed(rows))
    assert groups["test"]["patient_ids"] == ["P0"]
    assert groups["train"]["patient_ids"] == ["P1"]
    assert groups["validation"]["patient_ids"] == ["P8"]
    assert all(len(part["pair_ids"]) == 2 for part in groups.values())
    with pytest.raises(ValueError, match="duplicate"):
        qa.validate_rows(rows + rows)


def test_conflicting_source_cannot_cross_patients():
    rows = [{"patient_id": p, "pair_id": p, "subject_target": "target" + p, "subject_p0": "src" + p}
            for p in ("P0", "P1")]
    paths = {p: {"source": "source" + p, "target": p} for p in ("P0", "P1")}
    with pytest.raises(ValueError, match="Conflicting"):
        qa.check_identity(rows, paths, {"sourceP0": "same", "sourceP1": "same", "P0": "a", "P1": "b"})


def test_audit_real_loader_and_detect_modified_input(tmp_path, monkeypatch):
    import nibabel as nib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "code"))
    monkeypatch.chdir(tmp_path)
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    shape = (128,) * 3
    masks = tmp_path / "masks"
    masks.mkdir()
    rows = []
    for index, patient in enumerate(("P2", "P0", "P1", "P8", "P3", "P4")):
        subject = f"CV_{index}"
        reg_path = f"{patient}_reg.nii.gz"
        rows.append(dict(patient_id=patient, pair_id="pair_" + patient, subject_p0=subject,
                         subject_target=subject + "_ven", phase_target="VENOUS",
                         out_reg_path=reg_path, status="FAILED" if index == 0 else "OK"))
        if not index:
            continue
        source = Path("CancerVerse_dbox") / subject
        source.mkdir(parents=True)
        data = np.full(shape, index, dtype=np.int16)
        data[:24] = -500
        if patient == "P3":
            data.fill(-1000)
        nib.save(nib.Nifti1Image(data, affine), source / "ct.nii.gz")
        nib.save(nib.Nifti1Image(data + 40, affine), reg_path)
        nib.save(nib.Nifti1Image(np.full(shape, 6, dtype=np.uint8), affine), masks / f"{subject}_mask.nii.gz")
        if patient != "P4":
            nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.uint8), affine), f"{patient}_reg_support.nii.gz")
    source_csv = Path("raw.csv")
    with source_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    before = source_csv.read_bytes()
    monkeypatch.setattr(sys, "argv", ["audit", "--manifest", "raw.csv", "--mask-dir", "masks",
                                     "--out-manifest", "clean.csv", "--out-splits", "splits.json"])
    qa.main()
    assert source_csv.read_bytes() == before
    report = json.loads(Path("splits.json").read_text())
    assert report["excluded_pair_ids"] == ["pair_P2", "pair_P3", "pair_P4"]
    assert report["scored_count"] == 3
    with pytest.raises(FileExistsError):
        qa.main()
    qa.verify_audited_inputs("clean.csv", "splits.json", masks, "total")
    Path("P1_reg.nii.gz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Frozen input changed"):
        qa.verify_audited_inputs("clean.csv", "splits.json", masks, "total")
