"""Class-imbalance weighting/sampling and Mixup/CutMix for image classification."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler


def compute_class_weights(targets: list[int] | np.ndarray, num_classes: int, mode: str = "sqrt") -> torch.Tensor:
    """Return normalized per-class weights (mean = 1.0) from training labels.

    Modes:
      - "sqrt":      1 / sqrt(n_c)         (gentle boost for minority classes, stable on vision datasets)
      - "balanced":  1 / n_c               (classic inverse-frequency weighting)
      - "effective": (1 - b) / (1 - b^n_c) (Cui et al., Class-Balanced Loss, b=0.999)
    """
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "sqrt":
        w = 1.0 / np.sqrt(counts)
    elif mode == "balanced":
        w = 1.0 / counts
    elif mode == "effective":
        beta = 0.999
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unknown class_weight mode: {mode!r}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def make_weighted_sampler(targets: list[int] | np.ndarray, num_classes: int, mode: str = "sqrt") -> WeightedRandomSampler:
    cw = compute_class_weights(targets, num_classes, mode=mode)
    sample_w = cw[torch.as_tensor(targets, dtype=torch.long)]
    return WeightedRandomSampler(weights=sample_w.double(), num_samples=len(targets), replacement=True)


class MixupCutmix:
    """Pure-PyTorch Mixup + CutMix returning (images, soft_targets). Works for any batch size."""

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        prob: float = 0.5,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.1,
    ):
        self.num_classes = num_classes
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.prob = float(prob)
        self.switch_prob = float(switch_prob)
        self.label_smoothing = float(label_smoothing)

    @property
    def enabled(self) -> bool:
        return (self.mixup_alpha > 0 or self.cutmix_alpha > 0) and self.prob > 0

    def _smooth_onehot(self, y: torch.Tensor) -> torch.Tensor:
        eps = self.label_smoothing
        off = eps / self.num_classes
        out = torch.full((y.size(0), self.num_classes), off, device=y.device, dtype=torch.float32)
        out.scatter_(1, y.unsqueeze(1), 1.0 - eps + off)
        return out

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_soft = self._smooth_onehot(y)
        bsz = x.size(0)
        if not self.enabled or bsz < 2 or np.random.rand() > self.prob:
            return x, y_soft

        use_cutmix = self.cutmix_alpha > 0 and (self.mixup_alpha <= 0 or np.random.rand() < self.switch_prob)
        perm = torch.randperm(bsz, device=x.device)

        if use_cutmix:
            lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
            _, _, h, w = x.shape
            cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
            cut_h, cut_w = int(round(h * cut_ratio)), int(round(w * cut_ratio))
            cy, cx = np.random.randint(h), np.random.randint(w)
            y1, y2 = max(0, cy - cut_h // 2), min(h, cy + cut_h // 2)
            x1, x2 = max(0, cx - cut_w // 2), min(w, cx + cut_w // 2)
            x_mixed = x.clone()
            x_mixed[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            x = x_mixed
            lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(h * w)
        else:
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            x = x * lam + x[perm] * (1.0 - lam)

        y_soft = y_soft * lam + y_soft[perm] * (1.0 - lam)
        return x, y_soft


def soft_cross_entropy(logits: torch.Tensor, y_soft: torch.Tensor, class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy for soft targets with optional per-class weighting."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    if class_weights is None:
        return -(y_soft * log_p).sum(dim=-1).mean()
    w = class_weights.to(logits.device, dtype=torch.float32)
    weighted = y_soft * w.unsqueeze(0)
    return -(weighted * log_p).sum() / weighted.sum().clamp_min(1e-8)
