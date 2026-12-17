"""Loss functions for 13-band Sentinel-2 cloud removal."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocessing.normalization import MultimodalNormalizer


def spectral_angle_loss(
    pred_refl: torch.Tensor,
    target_refl: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Numerically safe Spectral Angle Mapper (SAM) loss in radians on FP32 reflectance."""
    p = pred_refl.float()
    t = target_refl.float()
    dot = (p * t).sum(dim=1)
    norm_p = torch.sqrt((p * p).sum(dim=1) + 1e-8)
    norm_t = torch.sqrt((t * t).sum(dim=1) + 1e-8)
    cos_sim = dot / (norm_p * norm_t + 1e-8)
    cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)
    angles = torch.acos(cos_sim)
    valid = (norm_p > 1e-3) & (norm_t > 1e-3)
    if valid.any():
        return angles[valid].mean()
    return angles.mean()


class CompositeReconstructionLoss(nn.Module):
    """Combined L1 + MSE (in normalized space) + SAM (in physical reflectance space)."""

    def __init__(
        self,
        normalizer: MultimodalNormalizer | None = None,
        l1_weight: float = 1.0,
        mse_weight: float = 0.25,
        sam_weight: float = 0.10,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.l1_weight = float(l1_weight)
        self.mse_weight = float(mse_weight)
        self.sam_weight = float(sam_weight)

    def forward(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Always compute losses in FP32 outside AMP autocast to prevent FP16 NaN under/overflow
        device_type = "cuda" if pred_norm.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            p32 = pred_norm.float()
            t32 = target_norm.float()
            l1 = F.l1_loss(p32, t32)
            mse = F.mse_loss(p32, t32)
            total = self.l1_weight * l1 + self.mse_weight * mse

            sam_val = 0.0
            if self.sam_weight > 0.0:
                if self.normalizer is not None:
                    # Do not zero-clamp before SAM so negative initial predictions retain smooth gradients
                    mean_t = torch.as_tensor(
                        self.normalizer.s2_mean_np, device=p32.device, dtype=torch.float32
                    ).unsqueeze(0)
                    std_t = torch.as_tensor(
                        self.normalizer.s2_std_np, device=p32.device, dtype=torch.float32
                    ).unsqueeze(0)
                    pred_refl = torch.clamp(p32 * std_t + mean_t, min=0.0, max=1.5)
                    target_refl = torch.clamp(t32 * std_t + mean_t, min=0.0, max=1.5)
                else:
                    pred_refl = p32
                    target_refl = t32
                sam = spectral_angle_loss(pred_refl, target_refl)
                total = total + self.sam_weight * sam
                sam_val = float(sam.detach().item())

        parts = {
            "loss_total": float(total.detach().item()),
            "loss_l1": float(l1.detach().item()),
            "loss_mse": float(mse.detach().item()),
            "loss_sam_rad": sam_val,
        }
        return total, parts
