"""Original time-series augmentation and numerically stable contrastive loss."""

import torch
import torch.nn.functional as F


def temporal_augment(x: torch.Tensor, *, jitter_std: float, scaling_std: float) -> torch.Tensor:
    """Mild amplitude perturbations; label-preservation is an empirical assumption."""
    if min(jitter_std, scaling_std) < 0:
        raise ValueError("Augmentation standard deviations must be nonnegative")
    scale = 1 + scaling_std * torch.randn(x.size(0), x.size(1), 1, device=x.device)
    return x * scale + jitter_std * torch.randn_like(x)


def ntxent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE, 2N anchors, correct positive indices and self masking."""
    if z1.shape != z2.shape or z1.ndim != 2 or z1.size(0) < 2:
        raise ValueError("Both views must be [batch>=2, embedding] with identical shapes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    n = z1.size(0)
    z = F.normalize(torch.cat((z1, z2), dim=0), dim=1)
    logits = z @ z.T / temperature
    logits.fill_diagonal_(-torch.inf)
    positives = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(logits, positives)
