from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from code.project10.eval_residual_metrics import (
    HU_MAX,
    HU_MIN,
    aggregate_metrics,
    compute_pair_metrics,
)
from code.project10.residual_baseline_guard import (
    assert_not_quarantined,
    load_and_verify_manifest,
    stamp_dev_artifact,
    write_json,
)

HU_SCALE = 1000.0  # Normalize [-1000, 1000] HU -> [-1, 1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualUNet3D(nn.Module):
    """Lightweight NCCT-anchored 3D U-Net predicting normalized Delta-HU."""

    def __init__(
        self,
        in_channels: int = 1,
        num_phases: int = 4,
        base_channels: int = 24,
    ) -> None:
        super().__init__()
        self.num_phases = num_phases
        c = base_channels
        # Input channels: NCCT (+ optional GI mask channels) + phase one-hot planes
        self.enc1 = ConvBlock3D(in_channels + num_phases, c)
        self.enc2 = ConvBlock3D(c, c * 2)
        self.enc3 = ConvBlock3D(c * 2, c * 4)
        self.bottleneck = ConvBlock3D(c * 4, c * 8)

        self.up3 = nn.ConvTranspose3d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c * 8, c * 4)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c * 4, c * 2)
        self.up1 = nn.ConvTranspose3d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c * 2, c)

        self.delta_head = nn.Conv3d(c, 1, kernel_size=1)
        # Zero-init so step 0 starts at exact Delta-HU = 0 (NCCT identity)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x_ncct_norm: torch.Tensor, phase_idx: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x_ncct_norm.shape
        phase_oh = F.one_hot(phase_idx.long(), num_classes=self.num_phases).float()
        phase_map = phase_oh.view(b, self.num_phases, 1, 1, 1).expand(b, self.num_phases, d, h, w)
        x = torch.cat([x_ncct_norm, phase_map], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        e3 = self.enc3(F.max_pool3d(e2, 2))
        bn = self.bottleneck(F.max_pool3d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(bn), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        delta_norm = self.delta_head(d1)
        return delta_norm


def residual_loss(
    pred_delta_norm: torch.Tensor,
    target_delta_norm: torch.Tensor,
    gi_mask: torch.Tensor | None = None,
    support_mask: torch.Tensor | None = None,
    gi_weight: float = 2.0,
) -> torch.Tensor:
    abs_err = torch.abs(pred_delta_norm - target_delta_norm)
    weights = torch.ones_like(abs_err)
    if support_mask is not None:
        weights = weights * support_mask.float()
    if gi_mask is not None:
        weights = weights + gi_weight * (gi_mask > 0).float() * (
            support_mask.float() if support_mask is not None else 1.0
        )
    return (abs_err * weights).sum() / weights.sum().clamp_min(1.0)


def train(args: argparse.Namespace) -> None:
    assert_not_quarantined(args.manifest, args.out_dir)
    seed_everything(args.seed)

    train_rows, manifest_sha = load_and_verify_manifest(
        manifest_path=Path(args.manifest),
        expected_sha256=args.expected_sha256,
        split="train",
        split_col=args.split_col,
        cluster_col=args.cluster_col,
    )
    val_rows, _ = load_and_verify_manifest(
        manifest_path=Path(args.manifest),
        expected_sha256=manifest_sha,
        split="val",
        split_col=args.split_col,
        cluster_col=args.cluster_col,
    )

    # TODO(codex): Build train_ds (61) and val_ds (16) from
    # code/project10/datasets/multiphase_paired_dataset.py with foreground-preserving
    # 128^3 crop enabled. Each batch dict should provide:
    #   "ncct_hu": FloatTensor [B, 1, D, H, W]
    #   "target_hu": FloatTensor [B, 1, D, H, W]
    #   "phase_idx": LongTensor [B]
    #   "gi_mask": LongTensor [B, 1, D, H, W] (optional)
    #   "support_mask": BoolTensor [B, 1, D, H, W] (optional)
    raise NotImplementedError("Wire MultiPhasePairedDataset train_ds / val_ds here.")

    # Uncomment once train_ds & val_ds are wired:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    # val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    #
    # model = ResidualUNet3D(in_channels=1, num_phases=args.num_phases, base_channels=args.base_channels).to(device)
    # opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    # scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    #
    # out_dir = Path(args.out_dir)
    # out_dir.mkdir(parents=True, exist_ok=True)
    # best_val_mae = float("inf")
    # history = []
    #
    # for epoch in range(1, args.epochs + 1):
    #     model.train()
    #     train_losses = []
    #     for batch in train_loader:
    #         ncct = batch["ncct_hu"].to(device).clamp(HU_MIN, HU_MAX) / HU_SCALE
    #         tgt = batch["target_hu"].to(device).clamp(HU_MIN, HU_MAX) / HU_SCALE
    #         phase = batch["phase_idx"].to(device)
    #         gi = batch.get("gi_mask")
    #         gi = gi.to(device) if gi is not None else None
    #         sup = batch.get("support_mask")
    #         sup = sup.to(device) if sup is not None else None
    #
    #         opt.zero_grad(set_to_none=True)
    #         with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
    #             pred_delta = model(ncct, phase)
    #             loss = residual_loss(pred_delta, tgt - ncct, gi_mask=gi, support_mask=sup, gi_weight=args.gi_weight)
    #         scaler.scale(loss).backward()
    #         scaler.unscale_(opt)
    #         nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    #         scaler.step(opt)
    #         scaler.update()
    #         train_losses.append(float(loss.item()))
    #     sched.step()
    #
    #     # Validation
    #     model.eval()
    #     val_metrics = []
    #     with torch.no_grad():
    #         for batch in val_loader:
    #             ncct_hu = batch["ncct_hu"].to(device).clamp(HU_MIN, HU_MAX)
    #             tgt_hu = batch["target_hu"].to(device).clamp(HU_MIN, HU_MAX)
    #             phase = batch["phase_idx"].to(device)
    #             pred_delta_hu = model(ncct_hu / HU_SCALE, phase) * HU_SCALE
    #             pred_hu = (ncct_hu + pred_delta_hu).clamp(HU_MIN, HU_MAX)
    #             val_metrics.append(
    #                 compute_pair_metrics(
    #                     pred_hu=pred_hu[0, 0].cpu().numpy(),
    #                     target_hu=tgt_hu[0, 0].cpu().numpy(),
    #                     ncct_hu=ncct_hu[0, 0].cpu().numpy(),
    #                     gi_mask=batch["gi_mask"][0, 0].numpy() if "gi_mask" in batch else None,
    #                     support_mask=batch["support_mask"][0, 0].numpy() if "support_mask" in batch else None,
    #                 )
    #             )
    #     agg = aggregate_metrics(val_metrics)
    #     val_mae = agg["global_mae_hu"]["mean"]
    #     history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_global_mae_hu": val_mae})
    #
    #     if val_mae < best_val_mae:
    #         best_val_mae = val_mae
    #         torch.save(
    #             {
    #                 "cohort_status": "DEVELOPMENT_ONLY",
    #                 "manifest_sha256": manifest_sha,
    #                 "epoch": epoch,
    #                 "model_state_dict": model.state_dict(),
    #                 "val_metrics": agg,
    #             },
    #             out_dir / "best_residual_unet3d.pt",
    #         )
    #
    # summary = stamp_dev_artifact(
    #     {
    #         "experiment": "priority2_residual_unet3d",
    #         "n_train": len(train_rows),
    #         "n_val": len(val_rows),
    #         "epochs": args.epochs,
    #         "best_val_global_mae_hu": best_val_mae,
    #         "history": history,
    #     },
    #     manifest_sha256=manifest_sha,
    # )
    # write_json(Path(args.summary_json), summary)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Priority 2 NCCT-Anchored Residual 3D U-Net")
    p.add_argument("--manifest", required=True, type=str)
    p.add_argument("--expected-sha256", default=None, type=str)
    p.add_argument("--split-col", default="split", type=str)
    p.add_argument("--cluster-col", default="cluster_id", type=str)
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument("--summary-json", required=True, type=str)
    p.add_argument("--epochs", default=2, type=int)
    p.add_argument("--batch-size", default=1, type=int)
    p.add_argument("--num-workers", default=4, type=int)
    p.add_argument("--lr", default=2e-4, type=float)
    p.add_argument("--base-channels", default=24, type=int)
    p.add_argument("--num-phases", default=4, type=int)
    p.add_argument("--gi-weight", default=2.0, type=float)
    p.add_argument("--seed", default=42, type=int)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())