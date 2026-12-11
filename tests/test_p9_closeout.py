"""CPU controls for matched patient analysis and provenance checks."""
import json

import pytest

from code.evaluation.p9_closeout import (
    ORGANS, TEACHER, exact_inputs, inventory, overlap, sha, summarize,
)


def test_paired_siblings_count_once_and_missing_prediction_fails():
    rows = []
    for scan, patient in (("a", "1"), ("b", "1"), ("c", "2")):
        for model in (TEACHER, "MedNeXt"):
            value = float(patient == "1" and model == "MedNeXt")
            rows.append(dict(subject_id=scan, patient_id=patient, model_name=model, mean_dice=value,
                             **{f"{o}_dice": value for o in ORGANS}))
    args = (["a", "b", "c"], [TEACHER, "MedNeXt"])
    result = summarize(rows, *args)["MedNeXt"]
    assert result["mean_dice"] == 0.5
    assert result["paired_differences"][TEACHER]["mean"] == 0.5
    assert result["zero_small_bowel_scans"] == ["c"]
    with pytest.raises(ValueError):
        summarize(rows[:-1], *args)
    with pytest.raises(ValueError):
        summarize(rows[:-1] + [rows[0]], *args)
    rows[0]["colon_dice"] = float("nan")
    with pytest.raises(ValueError):
        summarize(rows, *args)


def test_training_overlap_requires_checkpoint_binding_and_clusters_siblings(tmp_path):
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"test")
    mapping = {"BDMAP_1": "PATIENT_1", "BDMAP_2": "PATIENT_1"}
    assert overlap(ckpt, mapping, [], mapping)["status"] == "unknown"
    (tmp_path / "train_manifest.json").write_text(json.dumps({
        "train_scans": ["BDMAP_1"], "val_scans": ["BDMAP_2"], "fold": 0,
        "checkpoint_sha256": sha(ckpt),
    }))
    result = overlap(ckpt, mapping, ["BDMAP_2"], mapping)
    assert result["train_validation_overlap"] == ["PATIENT_1"]
    assert result["benchmark_train_overlap"] == ["BDMAP_2"]
    assert result["jhu_train_overlap"] == ["BDMAP_1", "BDMAP_2"]
    ckpt.write_bytes(b"changed")
    assert overlap(ckpt, mapping, [], mapping)["status"] == "unverified_manifest"


def test_no_duplicate_subjects_or_support_mask_as_prediction(tmp_path):
    table = tmp_path / "audit.csv"
    table.write_text("subject_id\na\na\n")
    with pytest.raises(ValueError):
        inventory(table)
    (tmp_path / "a_consensus_support.nii.gz").touch()
    pred = tmp_path / "a_consensus.nii.gz"
    pred.touch()
    exact_inputs(tmp_path, {"EnsembleConsensus": tmp_path}, ["a"])
    visible = list((tmp_path / "evaluation_inputs/EnsembleConsensus").iterdir())
    assert [p.resolve() for p in visible] == [pred]
