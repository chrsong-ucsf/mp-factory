"""CPU regression tests for residual closeout, executed in the Slurm pytest job."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from project10.evaluation.evaluate_ncct_residual import (
    METRICS, arrays, fit_offsets, load_diffusion, metrics, summarize,
)
from project10.training.train_ncct_residual import (
    NCCTResidualNet, export_training_state, masked_residual_loss, split_indices,
)


def test_partition_rejects_leakage_and_unassigned_cases():
    df = pd.DataFrame(dict(pair_id=["a", "b"], patient_id=["1", "2"], audit_status="scored"))
    parts = {"train": {"pair_ids": ["a"], "patient_ids": ["1"]},
             "validation": {"pair_ids": ["b"], "patient_ids": ["2"]}}
    assert split_indices(df, parts) == {"train": [0], "validation": [1]}
    extra = pd.DataFrame([dict(pair_id="c", patient_id="3", audit_status="scored")])
    with pytest.raises(ValueError, match="assignment"):
        split_indices(pd.concat([df, extra], ignore_index=True), parts)
    df.loc[1, "patient_id"] = "1"
    parts["validation"]["patient_ids"] = ["1"]
    with pytest.raises(ValueError, match="overlapping patients"):
        split_indices(df, parts)


def test_zero_initialization_and_missing_support():
    source = torch.rand(1, 1, 8, 8, 8)
    labels = torch.ones_like(source)
    pred = NCCTResidualNet(channels=8)(source, labels, torch.tensor([3]))
    assert torch.equal(pred, source)
    with pytest.raises(ValueError, match="No observed"):
        masked_residual_loss(pred, source, torch.zeros_like(source), labels)
    loss = masked_residual_loss(pred, source + .05, torch.ones_like(source), labels)
    loss.backward()
    assert torch.isfinite(loss)


def test_restore_exports_previous_history_and_winner(tmp_path):
    history = [{"epoch": 1}, {"epoch": 2}]
    winners = {"hu": {"epoch": 1, "value": 10.0}}
    for _ in range(2):
        export_training_state(tmp_path, history, winners)
    with (tmp_path / "residual_training_log.csv").open() as stream:
        assert [r["epoch"] for r in csv.DictReader(stream)] == ["1", "2"]
    assert torch.load(tmp_path / "best_residual_hu.pt", weights_only=True) == winners["hu"]


def test_train_only_phase_offset_and_common_support():
    class Data:
        df = pd.DataFrame({"patient_id": ["A", "A", "B", "C"]})

        def __getitem__(self, i):
            assert i < 3, "test target accessed during baseline fit"
            source = torch.zeros((1, 8, 8, 8))
            return {"phase": "VENOUS", "ncct": source, "target": source + (i * .01),
                    "target_support": torch.ones_like(source)}

    offsets, pooled = fit_offsets(Data(), [0, 1, 2])
    assert offsets["VENOUS"] == pytest.approx(25)
    assert pooled == pytest.approx(25)
    batch = Data()[0]
    batch["target_support"][0, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="Full target support"):
        arrays(batch)


def test_patient_means_and_paired_deltas():
    rows = []
    for patient, value in (("A", 1), ("A", 3), ("B", 8)):
        for method, offset in (("ncct", 2), ("residual", 0)):
            rows.append(dict(dict.fromkeys(METRICS), patient_id=patient, phase="VENOUS",
                             method=method, tissue_mae_hu=value + offset))
    summary, differences = summarize(rows, ["ncct", "residual"])
    assert summary["VENOUS"]["residual"]["tissue_mae_hu"]["mean"] == 5
    assert differences["VENOUS"]["ncct"]["tissue_mae_hu"]["ci95"] == [-2, -2]
    assert summary["VENOUS"]["ncct"]["colon_mae_hu"]["mean"] is None
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(rows[:-1], ["ncct", "residual"])


def test_organ_support_and_diffusion_phase(tmp_path):
    target = np.zeros((8, 8, 8), dtype=np.float32)
    vals = metrics(target + 20, target, target == 0, target + 1, lambda _: np.nan)
    assert vals["stomach_mae_hu"] == 20
    assert vals["duodenum_mae_hu"] is None
    assert vals["segmentation_dice"] is None
    row = {"subject_p0": "x", "out_reg_path": "pair_reg.nii.gz"}
    meta = {"subject_p0": "x", "pair_name": "pair", "target_phase": 2}
    (tmp_path / "pair_provenance.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="phase mismatch"):
        load_diffusion(tmp_path, row, {"phase_id": 3}, np.eye(4), {}, {}, {})
