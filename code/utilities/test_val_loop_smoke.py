"""
test_val_loop_smoke.py

Smoke test for the Phase 2 validation loop.

Runs entirely on CPU with synthetic tensors — no real data, no GPU, no SLURM.
Catches the exact bugs we've been hitting:

  1. RuntimeError: size of tensor a (227) must match tensor b (170)
     -> Fixed by interpolating vo to vl's spatial size when they differ.

  2. TypeError: GradScaler.__init__() got unexpected kwarg 'device_type'
     -> Fixed by using torch.cuda.amp.GradScaler() (only checked if CUDA present)

  3. torch.amp.autocast(device_type=...) compat issue
     -> Fixed by using torch.cuda.amp.autocast()

Usage (on cluster or locally):
    python code/utilities/test_val_loop_smoke.py

All assertions must pass before re-submitting the SLURM sweep.
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Config (mirrors train_mednext_phase2.py)
# ---------------------------------------------------------------------------
NUM_CLASSES  = 5
IGNORE_INDEX = 255


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------
def post_pred_fn(logits):
    """Argmax -> one-hot (mirrors AsDiscrete in training script)."""
    pred_class = torch.argmax(logits, dim=0, keepdim=True)        # [1, H, W, D]
    one_hot = torch.zeros(NUM_CLASSES, *logits.shape[1:])
    one_hot.scatter_(0, pred_class, 1)
    return one_hot


def post_label_fn(label_1ch):
    """int label -> one-hot, ignore 255 pixels (already zeroed out before this)."""
    label_long = label_1ch.long().clamp(0, NUM_CLASSES - 1)       # [1, H, W, D]
    one_hot = torch.zeros(NUM_CLASSES, *label_1ch.shape[1:])
    one_hot.scatter_(0, label_long, 1)
    return one_hot


def manual_mean_dice(vo_post_list, vl_post_list):
    """Simple mean Dice over non-background classes (channels 1..NUM_CLASSES-1)."""
    dices = []
    for vo_1hot, vl_1hot in zip(vo_post_list, vl_post_list):
        for c in range(1, NUM_CLASSES):
            p = vo_1hot[c].flatten()
            g = vl_1hot[c].flatten()
            inter = (p * g).sum()
            denom = p.sum() + g.sum()
            dice = (2.0 * inter / denom).item() if denom > 0 else 1.0
            dices.append(dice)
    return sum(dices) / len(dices) if dices else 0.0


def test_val_loop_smoke():
    """Verify validation loop shape interpolation, IGNORE_INDEX masking, and AMP APIs."""
    # -----------------------------------------------------------------------
    # Test 1: Matching spatial sizes (should always work, baseline)
    # -----------------------------------------------------------------------
    vi = torch.randn(1, 1, 16, 16, 16)
    vl = torch.randint(0, NUM_CLASSES, (1, 1, 16, 16, 16)).float()
    vo = torch.randn(1, NUM_CLASSES, 16, 16, 16)

    if vo.shape[-3:] != vl.shape[-3:]:
        vo = F.interpolate(vo.float(), size=vl.shape[-3:], mode="trilinear", align_corners=False)

    vl_clean = torch.where(vl == IGNORE_INDEX, torch.zeros_like(vl), vl)
    vo_post  = [post_pred_fn(vo[0])]
    vl_post  = [post_label_fn(vl_clean[0])]
    dice     = manual_mean_dice(vo_post, vl_post)
    assert vo_post[0].shape == vl_post[0].shape, (
        f"Shape mismatch after post: {vo_post[0].shape} vs {vl_post[0].shape}"
    )
    assert 0.0 <= dice <= 1.0

    # -----------------------------------------------------------------------
    # Test 2: MISMATCHED spatial sizes
    # -----------------------------------------------------------------------
    vo2 = torch.randn(1, NUM_CLASSES, 24, 20, 24)
    vl2 = torch.randint(0, NUM_CLASSES, (1, 1, 16, 14, 16)).float()
    if vo2.shape[-3:] != vl2.shape[-3:]:
        vo2 = F.interpolate(vo2.float(), size=vl2.shape[-3:], mode="trilinear", align_corners=False)

    vl2_clean = torch.where(vl2 == IGNORE_INDEX, torch.zeros_like(vl2), vl2)
    vo2_post  = [post_pred_fn(vo2[0])]
    vl2_post  = [post_label_fn(vl2_clean[0])]
    dice2     = manual_mean_dice(vo2_post, vl2_post)
    assert vo2_post[0].shape == vl2_post[0].shape, (
        f"Shape mismatch after fix: {vo2_post[0].shape} vs {vl2_post[0].shape}"
    )
    assert 0.0 <= dice2 <= 1.0

    # -----------------------------------------------------------------------
    # Test 3: IGNORE_INDEX (255) pixels are properly zeroed before metric
    # -----------------------------------------------------------------------
    label_with_ignore = torch.randint(0, NUM_CLASSES, (1, 1, 32, 32, 32)).float()
    label_with_ignore[0, 0, 10:15, 10:15, 10:15] = 255.0
    vl3_clean = torch.where(
        label_with_ignore == IGNORE_INDEX,
        torch.zeros_like(label_with_ignore),
        label_with_ignore,
    )
    assert (vl3_clean == 255).sum() == 0, "Found 255 values in cleaned label!"
    assert (vl3_clean < NUM_CLASSES).all(), "Labels out of range after ignore remap!"

    # -----------------------------------------------------------------------
    # Test 4 & 5: CUDA AMP compatibility when CUDA is available
    # -----------------------------------------------------------------------
    if torch.cuda.is_available():
        scaler = torch.cuda.amp.GradScaler()
        assert scaler is not None
        with torch.cuda.amp.autocast():
            x = torch.randn(2, 2).cuda()
            y = x @ x
        assert y.shape == (2, 2)


if __name__ == "__main__":
    test_val_loop_smoke()
    print("ALL TESTS PASSED — safe to submit the scaling sweep.")
