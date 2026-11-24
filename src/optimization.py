"""Multi-task gradient probing, PCGrad projection, and GradNorm controllers.

Provides:
    - shared_encoder_params: Trainable parameters of MultiTaskUNet's shared encoder.
    - shared_grad_anchor_param: Last trainable weight tensor in the shared encoder.
    - pcgrad_project: Exact Yu et al. (2020) PCGrad projection (from src.models).
    - probe_shared_gradients: Cosine similarity and L2 norms on shared encoder grads.
    - GradNormParamController: Log-weight GradNorm wrapper around GradNormBalancer.
    - GradNormCanonicalController: Canonical Chen et al. (2018) GradNorm controller.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.config import GRADNORM_WEIGHT_CLAMP
from src.models import GradNormBalancer, pcgrad_project


def _resolve_shared_encoder(model: nn.Module) -> nn.Module:
    """Return the shared encoder module, unwrapping ``torch.compile`` if needed."""
    base = model._orig_mod if hasattr(model, "_orig_mod") else model
    if hasattr(base, "unet") and hasattr(base.unet, "encoder"):
        return base.unet.encoder
    if hasattr(base, "encoder"):
        return base.encoder
    raise AttributeError(
        f"Expected model with 'unet.encoder' or 'encoder', got {type(base).__name__}"
    )


def shared_encoder_params(model: nn.Module) -> list[torch.nn.Parameter]:
    """Return trainable parameters of ``MultiTaskUNet``'s shared encoder."""
    encoder = _resolve_shared_encoder(model)
    return [p for p in encoder.parameters() if p.requires_grad]


def shared_grad_anchor_param(model: nn.Module) -> torch.nn.Parameter:
    """Return the last trainable weight tensor in the shared encoder."""
    params = shared_encoder_params(model)
    if not params:
        raise ValueError("Shared encoder has no trainable parameters.")
    for param in reversed(params):
        if param.ndim >= 2:
            return param
    return params[-1]


def probe_shared_gradients(
    model: nn.Module,
    loss_cls: torch.Tensor,
    loss_seg: torch.Tensor,
    w_seg: float,
    w_cls: float,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute float32 L2 norms and cosine similarity of shared-encoder gradients."""
    params = shared_encoder_params(model)
    if not params:
        return {
            "cos_sim": 0.0,
            "norm_cls": 0.0,
            "norm_seg": 0.0,
            "w_seg": float(w_seg),
            "w_cls": float(w_cls),
        }

    g_cls = torch.autograd.grad(
        loss_cls.float(), params, retain_graph=True, allow_unused=True
    )
    g_seg = torch.autograd.grad(
        loss_seg.float(), params, retain_graph=True, allow_unused=True
    )

    device = params[0].device
    sq_cls = torch.zeros((), dtype=torch.float32, device=device)
    sq_seg = torch.zeros((), dtype=torch.float32, device=device)
    dot_t = torch.zeros((), dtype=torch.float32, device=device)

    for gc, gs in zip(g_cls, g_seg):
        if gc is not None:
            fc = gc.detach().float()
            sq_cls = sq_cls + (fc * fc).sum()
        if gs is not None:
            fs = gs.detach().float()
            sq_seg = sq_seg + (fs * fs).sum()
        if gc is not None and gs is not None:
            dot_t = dot_t + (fc * fs).sum()

    norm_cls = float(torch.sqrt(sq_cls).item())
    norm_seg = float(torch.sqrt(sq_seg).item())
    dot = float(dot_t.item())
    if norm_cls > eps and norm_seg > eps:
        cos_val = dot / (norm_cls * norm_seg)
        cos_sim = max(-1.0, min(1.0, float(cos_val)))
    else:
        cos_sim = 0.0

    return {
        "cos_sim": float(cos_sim),
        "norm_cls": float(norm_cls),
        "norm_seg": float(norm_seg),
        "w_seg": float(w_seg),
        "w_cls": float(w_cls),
    }


def _anchor_grad_norm(loss: torch.Tensor, shared_param: torch.nn.Parameter) -> torch.Tensor:
    """Compute detached float32 L2 gradient norm of ``loss`` wrt ``shared_param``."""
    grad = torch.autograd.grad(
        loss, shared_param, retain_graph=True, allow_unused=True
    )[0]
    if grad is None:
        return torch.zeros((), dtype=torch.float32, device=shared_param.device)
    return grad.detach().float().norm().to(device=shared_param.device)


def _relative_rate_factor(
    losses: torch.Tensor,
    initial_losses: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Compute GradNorm inverse relative training rate factors ``r_i(t)^alpha``."""
    inv_rates = losses / (initial_losses + 1e-8)
    inv_rates = inv_rates / inv_rates.mean().clamp(min=1e-8)
    return inv_rates ** alpha


class GradNormParamController:
    """Parameterized log-weight GradNorm controller wrapping ``GradNormBalancer``.

    Matches legacy ``train_single_run`` initialization (5.0 / 1.0 task weights
    normalized to sum to 2.0 across updates) and produces a combined loss
    differentiable wrt both model parameters and ``GradNormBalancer`` weights
    with strict gradient separation.
    """

    def __init__(
        self,
        alpha: float = 1.5,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.balancer = GradNormBalancer(
            init_seg=5.0,
            init_cls=1.0,
            alpha=alpha,
            weight_clamp=GRADNORM_WEIGHT_CLAMP,
        ).to(self.device)
        self.balancer.normalize_()

    def parameters(self) -> list[torch.nn.Parameter]:
        """Return trainable parameters of the underlying ``GradNormBalancer``."""
        return list(self.balancer.parameters())

    def current_weights(self) -> tuple[float, float]:
        """Return current ``(w_seg, w_cls)`` weights as Python floats."""
        with torch.no_grad():
            w = self.balancer.weights()
            return float(w[0].item()), float(w[1].item())

    def normalize_(self) -> None:
        """Renormalize underlying log-weights so task weights sum to 2.0."""
        self.balancer.normalize_()

    def compute_loss(
        self,
        loss_seg: torch.Tensor,
        loss_cls: torch.Tensor,
        shared_param: torch.nn.Parameter,
    ) -> tuple[torch.Tensor, float, float]:
        """Compute combined model + GradNorm loss and return ``(total_loss, w_seg, w_cls)``."""
        seg_f = loss_seg.float()
        cls_f = loss_cls.float()

        if not bool(self.balancer.has_initial_losses.item()):
            self.balancer.set_initial_losses(seg_f.detach(), cls_f.detach())

        norm_seg = _anchor_grad_norm(seg_f, shared_param)
        norm_cls = _anchor_grad_norm(cls_f, shared_param)
        norms = torch.stack([norm_seg, norm_cls]).to(device=self.device)

        with torch.no_grad():
            losses = torch.stack([seg_f.detach(), cls_f.detach()]).to(device=self.device)
            rate_factor = _relative_rate_factor(
                losses, self.balancer.initial_losses, self.balancer.alpha
            )
            w_det = self.balancer.weights().detach().to(device=self.device)
            target = (w_det * norms).mean() * rate_factor

        w = self.balancer.weights()
        w_seg_f = w[0].detach().to(device=seg_f.device)
        w_cls_f = w[1].detach().to(device=cls_f.device)
        weighted_task_loss = w_seg_f * seg_f + w_cls_f * cls_f
        gradnorm_loss = torch.sum(torch.abs(w * norms - target)).to(device=seg_f.device)
        total_loss = weighted_task_loss + gradnorm_loss

        return total_loss, float(w[0].detach().item()), float(w[1].detach().item())


class GradNormCanonicalController:
    """Canonical Chen et al. (2018) GradNorm controller with dedicated Adam optimizer."""

    def __init__(
        self,
        alpha: float = 1.5,
        lr: float = 0.025,
        init_weights: tuple[float, float] = (5.0 / 3.0, 1.0 / 3.0),
        device: str | torch.device = "cpu",
    ) -> None:
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.device = torch.device(device)
        self.weights = nn.Parameter(
            torch.tensor(
                [float(init_weights[0]), float(init_weights[1])],
                dtype=torch.float32,
                device=self.device,
            )
        )
        self.optimizer = torch.optim.Adam([self.weights], lr=self.lr)
        self.initial_losses: torch.Tensor | None = None

    def current_weights(self) -> tuple[float, float]:
        """Return current ``(w_seg, w_cls)`` weights as Python floats."""
        with torch.no_grad():
            return float(self.weights[0].item()), float(self.weights[1].item())

    def step_weights(
        self,
        loss_seg: torch.Tensor,
        loss_cls: torch.Tensor,
        shared_param: torch.nn.Parameter,
    ) -> tuple[float, float]:
        """Update task weights via one canonical GradNorm step and return ``(w_seg, w_cls)``."""
        seg_f = loss_seg.float()
        cls_f = loss_cls.float()

        if self.initial_losses is None:
            self.initial_losses = torch.stack(
                [seg_f.detach(), cls_f.detach()]
            ).to(device=self.device)

        norm_seg = _anchor_grad_norm(seg_f, shared_param)
        norm_cls = _anchor_grad_norm(cls_f, shared_param)
        norms = torch.stack([norm_seg, norm_cls]).to(device=self.device)

        g_weighted = torch.abs(self.weights) * norms
        with torch.no_grad():
            losses = torch.stack([seg_f.detach(), cls_f.detach()]).to(device=self.device)
            rate_factor = _relative_rate_factor(
                losses, self.initial_losses, self.alpha
            )
            target = g_weighted.detach().mean() * rate_factor

        l_grad = torch.sum(torch.abs(g_weighted - target))
        self.optimizer.zero_grad(set_to_none=True)
        l_grad.backward()
        self.optimizer.step()

        with torch.no_grad():
            self.weights.clamp_(min=0.1, max=1.9)
            self.weights.mul_(2.0 / self.weights.sum().clamp(min=1e-8))

        return self.current_weights()


__all__ = [
    "shared_encoder_params",
    "shared_grad_anchor_param",
    "pcgrad_project",
    "probe_shared_gradients",
    "GradNormParamController",
    "GradNormCanonicalController",
]
