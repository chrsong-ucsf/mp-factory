import csv
from pathlib import Path

import pytest
import torch

from code.project10.datasets.residual_baseline_guard import (
    assert_not_quarantined,
    load_and_verify_manifest,
    sha256_file,
)
from code.project10.training.train_residual_unet3d import ResidualUNet3D


def _write_fake_manifest(path: Path, leak_cluster: bool = False) -> str:
    rows = []
    for i in range(61):
        rows.append({"split": "train", "cluster_id": f"c_tr_{i}"})
    for i in range(16):
        cid = "c_tr_0" if (leak_cluster and i == 0) else f"c_va_{i}"
        rows.append({"split": "val", "cluster_id": cid})
    for i in range(10):
        rows.append({"split": "test", "cluster_id": f"c_te_{i}"})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "cluster_id"])
        w.writeheader()
        w.writerows(rows)
    return sha256_file(path)


def test_test_split_is_locked(tmp_path: Path) -> None:
    m = tmp_path / "manifest.csv"
    sha = _write_fake_manifest(m)
    with pytest.raises(PermissionError):
        load_and_verify_manifest(m, expected_sha256=sha, split="test")


def test_sha_mismatch_raises(tmp_path: Path) -> None:
    m = tmp_path / "manifest.csv"
    _write_fake_manifest(m)
    with pytest.raises(ValueError, match="SHA-256"):
        load_and_verify_manifest(m, expected_sha256="0" * 64, split="val")


def test_cluster_leakage_raises(tmp_path: Path) -> None:
    m = tmp_path / "manifest.csv"
    sha = _write_fake_manifest(m, leak_cluster=True)
    with pytest.raises(ValueError, match="Cluster leakage"):
        load_and_verify_manifest(m, expected_sha256=sha, split="val")


def test_quarantine_blocks_stage2_and_phase3() -> None:
    with pytest.raises(ValueError, match="Quarantined"):
        assert_not_quarantined("results/ensemble_out/scan_consensus.nii.gz")
    with pytest.raises(ValueError, match="Quarantined"):
        assert_not_quarantined("checkpoints/stage2_diffusion.pt")


def test_residual_unet3d_zero_init_identity() -> None:
    model = ResidualUNet3D(in_channels=1, num_phases=4, base_channels=8)
    x = torch.randn(1, 1, 32, 32, 32)
    phase = torch.tensor([1])
    delta = model(x, phase)
    assert delta.shape == x.shape
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6)