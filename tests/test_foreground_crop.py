import pytest
import torch
from monai.data import MetaTensor

from code.project10.datasets.multiphase_paired_dataset import foreground_crop


def test_foreground_crop_moves_shared_window_and_requires_support():
    mask = MetaTensor(torch.zeros((1, 20, 20, 20)))
    mask[0, 1, 2, 3] = 3
    support = MetaTensor(torch.ones_like(mask))
    result = foreground_crop({"mask": mask, "target_support": support, "target": mask.clone()}, shape=(8, 8, 8))
    assert result["mask"].shape == (1, 8, 8, 8)
    assert (result["mask"] == 3).sum() == 1
    assert torch.equal(result["mask"], result["target"])
    assert result["target_support"].all()
    support.zero_()
    with pytest.raises(ValueError, match="full observed"):
        foreground_crop({"mask": mask, "target_support": support}, shape=(8, 8, 8))
