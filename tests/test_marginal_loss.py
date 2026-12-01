"""
tests/test_marginal_loss.py
===========================
Unit tests for MarginalDiceCELoss (Shi et al., 2020 formulation).
"""

import torch
import pytest
import numpy as np
from code.training.marginal_loss import MarginalDiceCELoss


def test_marginal_loss_fully_supervised():
    loss_fn = MarginalDiceCELoss(num_classes=5)
    logits = torch.randn(2, 5, 16, 16, 16, requires_grad=True)
    targets = torch.randint(0, 5, (2, 16, 16, 16))
    reviewed = torch.ones((2, 5), dtype=torch.uint8)

    loss = loss_fn(logits, targets, reviewed_classes=reviewed)
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None

    with pytest.raises(ValueError, match="present_classes"):
        loss_fn(logits, targets, present_classes=[0, 1, 2, 3, 4])


def test_marginal_loss_missing_class_no_false_negative_penalty():
    """
    If class 3 (small bowel) is excluded from reviewed_classes, predicting high logits for class 3
    in an unlabeled region (target=0) should NOT increase the marginal loss because class 3
    is included in P_marginal = P(0) + P(3).
    """
    loss_fn = MarginalDiceCELoss(num_classes=5)

    B, C, D, H, W = 1, 5, 8, 8, 8
    targets = torch.zeros(B, D, H, W, dtype=torch.long)
    reviewed = torch.tensor([[1, 1, 1, 0, 1]], dtype=torch.uint8)

    logits_bg = torch.zeros(B, C, D, H, W)
    logits_bg[:, 0] = 10.0

    logits_missing = torch.zeros(B, C, D, H, W)
    logits_missing[:, 3] = 10.0

    loss_bg = loss_fn(logits_bg, targets, reviewed_classes=reviewed)
    loss_missing = loss_fn(logits_missing, targets, reviewed_classes=reviewed)

    assert abs(loss_bg.item() - loss_missing.item()) < 1e-3


def test_marginal_loss_ignore_index():
    loss_fn = MarginalDiceCELoss(num_classes=5, ignore_index=255)
    logits = torch.randn(1, 5, 8, 8, 8, requires_grad=True)
    targets = torch.full((1, 8, 8, 8), 255, dtype=torch.long)
    reviewed = torch.ones((1, 5), dtype=torch.uint8)

    loss = loss_fn(logits, targets, reviewed_classes=reviewed)
    assert loss.item() == 0.0 or abs(loss.item()) < 1e-5

    with pytest.raises(ValueError, match="reviewed_classes"):
        loss_fn(logits, targets)


def test_marginal_loss_heterogeneous_batch():
    """
    Test heterogeneous batch where Case 1 has stomach+duodenum reviewed
    and Case 2 has small bowel+colon reviewed.
    """
    loss_fn = MarginalDiceCELoss(num_classes=5)
    logits = torch.randn(2, 5, 8, 8, 8, requires_grad=True)
    targets = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    targets[0, 2:4, 2:4, 2:4] = 1  # stomach in case 1
    targets[1, 2:4, 2:4, 2:4] = 3  # small bowel in case 2

    # Case 0: reviewed [0, 1, 2] (stomach, duodenum); missing [3, 4]
    # Case 1: reviewed [0, 3, 4] (small bowel, colon); missing [1, 2]
    reviewed_classes = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1],
    ], dtype=torch.uint8)

    loss = loss_fn(logits, targets, reviewed_classes=reviewed_classes)
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None


def test_ensemble_legacy_probs_without_affine_no_nameerror(tmp_path, capsys):
    import nibabel as nib
    from code.evaluation.evaluate_multi_model_ensemble import evaluate_subject

    shape = (8, 8, 8)
    affine = np.diag([1.5, 1.5, 2.0, 1.0])

    mask0 = np.zeros(shape, dtype=np.uint8)
    mask0[2:6, 2:6, 2:6] = 1
    mask1 = mask0.copy()

    seg0 = tmp_path / "sub1_gi_seg.nii.gz"
    seg1 = tmp_path / "sub2_gi_seg.nii.gz"
    nib.save(nib.Nifti1Image(mask0, affine), str(seg0))
    nib.save(nib.Nifti1Image(mask1, affine), str(seg1))

    # Legacy _gi_probs.npz without explicit 'affine' metadata -> uses model_affines[0]
    probs0 = np.zeros((5,) + shape, dtype=np.float32)
    probs0[0] = 1.0
    probs0[0, 2:6, 2:6, 2:6] = 0.4
    probs0[1, 2:6, 2:6, 2:6] = 0.6
    np.savez_compressed(tmp_path / "sub1_gi_probs.npz", probs=probs0)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    res = evaluate_subject("sub1", [str(seg0), str(seg1)], ["MedNeXt", "Swin-UNETR"], str(out_dir))
    captured = capsys.readouterr()
    assert res["status"] == "SUCCESS"
    assert "model_affines" not in captured.out
    assert "Probability Grid Warning" not in captured.out
    assert res["mean_uncertainty"] > 0.0


def test_benchmark_p9_independent_study_betti0_and_affine(tmp_path, monkeypatch):
    import nibabel as nib
    from code.evaluation.benchmark_p9_independent_study import run_benchmark

    monkeypatch.chdir(tmp_path)
    shape = (12, 12, 12)
    affine = np.diag([1.5, 1.5, 2.0, 1.0])

    gt = np.zeros(shape, dtype=np.uint8)
    gt[2:10, 2:10, 2:10] = 1  # Stomach (class 1)

    gt_dir = tmp_path / "gt"
    t_dir = tmp_path / "teacher"
    m_dir = tmp_path / "majority"
    e_dir = tmp_path / "ensemble"
    s_dir = tmp_path / "student"
    out_dir = tmp_path / "out"
    for d in (gt_dir, t_dir, m_dir, e_dir, s_dir):
        d.mkdir()

    nib.save(nib.Nifti1Image(gt, affine), str(gt_dir / "PT_01.nii.gz"))
    # Include matching and mismatched-shape prediction to exercise nip.resample_from_to & compute_betti0_numpy
    nib.save(nib.Nifti1Image(gt, affine), str(t_dir / "PT_01.nii.gz"))
    nib.save(nib.Nifti1Image(gt[::2, ::2, ::2], np.diag([3.0, 3.0, 4.0, 1.0])), str(m_dir / "PT_01.nii.gz"))
    nib.save(nib.Nifti1Image(gt, affine), str(e_dir / "PT_01.nii.gz"))
    nib.save(nib.Nifti1Image(gt, affine), str(s_dir / "PT_01.nii.gz"))

    summary = run_benchmark(
        independent_gt_dir=str(gt_dir),
        teacher_dir=str(t_dir),
        majority_dir=str(m_dir),
        ensemble_dir=str(e_dir),
        student_dir=str(s_dir),
        out_dir=str(out_dir),
        require_independent_gt=True,
    )
    assert summary["status"] == "COMPLETED"
    assert summary["n_cases"] == 1
    assert summary["missing_predictions"] == 0
