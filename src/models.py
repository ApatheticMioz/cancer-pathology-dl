"""Multi-task UNet architecture and GradNorm loss balancer.

Provides:
    - MultiTaskUNet: Hard parameter-sharing UNet with shared encoder,
      separate segmentation head (via SMP decoder) and classification head.
    - GradNormBalancer: Dynamic multi-task loss weighting following
      Chen et al., "GradNorm: Gradient Normalization for Adaptive Loss
      Balancing in Multi-task Learning", ICML 2018.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class GradNormBalancer(nn.Module):
    """GradNorm dynamic loss balancer for two tasks.

    Maintains learnable log-weights for segmentation and classification losses.
    After each batch, gradient magnitudes on shared parameters are balanced
    so that neither task dominates training.

    Args:
        init_seg: Initial segmentation loss weight.
        init_cls: Initial classification loss weight.
        alpha: GradNorm asymmetry exponent (default 1.5).
    """

    def __init__(self, init_seg: float, init_cls: float, alpha: float,
                 weight_clamp: float = 10.0):
        super().__init__()
        init = torch.tensor([float(init_seg), float(init_cls)], dtype=torch.float32)
        self.log_weights = nn.Parameter(torch.log(init.clamp(min=1e-4)))
        self.alpha = float(alpha)
        # Defense-in-depth bound on the task-weight ratio. ``normalize_`` already
        # rescales the weights to sum to 2 each step, but the *log*-weights are
        # free parameters updated by the GradNorm objective between steps; if a
        # hard batch drives one log-weight far positive, ``exp()`` can overflow
        # float32 (exp(>~88) -> inf) and the combined loss becomes non-finite.
        # Clamping the log-weights to +/-log(weight_clamp) caps each weight at
        # ``weight_clamp`` (and its reciprocal at the low end) so the task-weight
        # ratio is bounded and ``exp()`` stays finite. PROTOCOL parameter: the
        # value is stamped into the run summary and referenced in the paper's
        # §4.1 protocol sentence.
        self.weight_clamp = float(weight_clamp)
        self._log_clamp = float(math.log(self.weight_clamp))
        self.register_buffer("initial_losses", torch.zeros(2, dtype=torch.float32))
        self.register_buffer("has_initial_losses", torch.tensor(False))

    def weights(self) -> torch.Tensor:
        """Return current (positive) loss weights (log-weights clamped)."""
        return torch.exp(self.log_weights.clamp(min=-self._log_clamp, max=self._log_clamp))

    def normalize_(self) -> None:
        """Project task weights onto the 2-sum simplex within ``[min_w, 2 - min_w]``."""
        min_w = math.exp(-self._log_clamp)
        with torch.no_grad():
            shifted = self.log_weights - self.log_weights.max()
            w = shifted.exp()
            w = w * (2.0 / w.sum())
            if w.numel() == 2:
                if (w < min_w).any():
                    min_idx = int(torch.argmin(w).item())
                    w[min_idx] = min_w
                    w[1 - min_idx] = 2.0 - min_w
            else:
                for _ in range(w.numel()):
                    below = w < min_w
                    if not below.any():
                        break
                    w = torch.where(below, torch.full_like(w, min_w), w)
                    free = ~below
                    if not free.any():
                        break
                    rem = 2.0 - float(w[below].sum().item())
                    free_sum = float(w[free].sum().item())
                    if free_sum > 0.0:
                        w[free] = w[free] * (rem / free_sum)
            self.log_weights.copy_(w.log())

    def set_initial_losses(self, seg_loss: torch.Tensor, cls_loss: torch.Tensor) -> None:
        """Record initial per-task losses for relative-rate computation."""
        with torch.no_grad():
            self.initial_losses.copy_(
                torch.tensor([float(seg_loss), float(cls_loss)], device=self.initial_losses.device)
            )
            self.has_initial_losses.fill_(True)


class MultiTaskUNet(nn.Module):
    """Multi-task U-Net with hard parameter sharing.

    Uses a shared SMP Unet encoder for feature extraction. The decoder +
    segmentation head produces pixel-wise masks, while a lightweight
    classification head (global-pool → MLP) produces class logits.

    Args:
        encoder_name: SMP encoder backbone (e.g., 'vgg16', 'mobilenet_v2').
        num_classes: Number of classification categories.
        seg_classes: Number of segmentation classes (1 = binary sigmoid).
        skip_connections: If False, bypass UNet decoder skip connections
            by zeroing intermediate encoder features (ablation study).
        encoder_weights: SMP pretrained-encoder tag (default 'imagenet').
            Pass None to build a randomly initialised encoder; required when
            checkpoint state dicts are loaded immediately afterwards on
            machines without Hub access.
    """

    def __init__(
        self,
        encoder_name: str,
        num_classes: int,
        seg_classes: int,
        skip_connections: bool = True,
        encoder_weights: str | None = "imagenet",
    ):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=seg_classes,
            activation=None,
        )
        self._skip_connections = skip_connections
        bottleneck_dim = self.unet.encoder.out_channels[-1]
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.unet.encoder(x)
        bottleneck = features[-1]

        if not self._skip_connections:
            features = [
                torch.zeros_like(f) for f in features[:-1]
            ] + [bottleneck]

        decoder_out = self.unet.decoder(features)
        seg_out = self.unet.segmentation_head(decoder_out)
        cls_out = self.cls_head(bottleneck)
        return seg_out, cls_out


def _shared_encoder_params(model) -> list:
    """Return the learnable shared-encoder parameters (bypass torch.compile)."""
    base = model._orig_mod if hasattr(model, "_orig_mod") else model
    return [p for p in base.unet.encoder.parameters() if p.requires_grad]


def _flatten_grads(params, grads) -> torch.Tensor:
    """Flatten the non-None gradient tuple into one 1-D float32 tensor (CPU).

    Entries whose gradient is ``None`` are skipped, preserving order.
    """
    parts = []
    for g in grads:
        if g is None:
            continue
        parts.append(g.detach().float().reshape(-1))
    if not parts:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat(parts)


def _unflatten_grads(params, grads_flat: torch.Tensor, non_none_mask: list) -> list:
    """Inverse of :func:`_flatten_grads`: split the flat tensor back per-parameter.

    ``non_none_mask[i]`` tells whether parameter ``i`` had a non-``None`` gradient
    (so it was included in the flat tensor). Non-included parameters yield ``None``.
    """
    out = []
    offset = 0
    for p, had in zip(params, non_none_mask):
        if not had:
            out.append(None)
            continue
        n = p.numel()
        out.append(grads_flat[offset:offset + n].view(p.shape))
        offset += n
    return out


def pcgrad_project(
    params: list,
    g_cls,
    g_seg,
    eps: float = 1e-12,
):
    """Exact PCGrad (Yu et al., NeurIPS 2020) projection for two task objectives.

    Given the *unscaled* gradients of the two weighted task losses with respect to
    a shared parameter group (``g_cls = grad(L_cls_w)`` and
    ``g_seg = grad(L_seg_w)``), detect conflict via their dot product and, when the
    dot product is strictly negative, project each gradient onto the normal plane
    of the other::

        g_cls_proj = g_cls - (dot / (||g_seg||^2 + eps)) * g_seg
        g_seg_proj = g_seg - (dot / (||g_cls||^2 + eps)) * g_cls

    Non-conflicting gradients (``dot >= 0``) are returned untouched. All dot/norm
    arithmetic is done in float32 so the result is exact and AMP-independent
    (callers pass already-unscaled float32 gradients).

    Args:
        params: The parameter list the gradients correspond to (order-matched to
            ``g_cls`` / ``g_seg``).
        g_cls / g_seg: Per-parameter gradient tuples (from ``torch.autograd.grad``
            with ``allow_unused=True``); ``None`` entries are treated as zero for
            a genuinely-unused parameter.
        eps: Numerical stabiliser added to the squared norms.

    Returns:
        Tuple ``(g_cls_proj, g_seg_proj)`` of per-parameter tuples (same shape and
        order as the inputs).
    """
    # For a shared parameter group both objectives flow through the same
    # parameters. A genuinely-unused parameter (None grad) is treated as zero,
    # which is the correct treatment.
    def _fill(g):
        filled = []
        for p, val in zip(params, g):
            if val is None:
                filled.append(torch.zeros_like(p, dtype=torch.float32))
            else:
                filled.append(val.detach().float())
        return filled

    g_cls_f = _fill(g_cls)
    g_seg_f = _fill(g_seg)

    f_cls = _flatten_grads(params, g_cls_f)
    f_seg = _flatten_grads(params, g_seg_f)

    dot = float((f_cls * f_seg).sum())
    if dot >= 0.0:
        # Non-conflicting: return the *original* (unfilled) inputs untouched.
        return g_cls, g_seg

    norm_cls_sq = float((f_cls * f_cls).sum())
    norm_seg_sq = float((f_seg * f_seg).sum())

    # Project onto the normal plane of the other task's gradient.
    f_cls_proj = f_cls - (dot / (norm_seg_sq + eps)) * f_seg
    f_seg_proj = f_seg - (dot / (norm_cls_sq + eps)) * f_cls

    all_present = [True] * len(params)
    return (
        _unflatten_grads(params, f_cls_proj, all_present),
        _unflatten_grads(params, f_seg_proj, all_present),
    )