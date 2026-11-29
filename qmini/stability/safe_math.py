"""Numerically safe primitives for low-precision and sparse neural networks."""
from __future__ import annotations

import math

from typing import Sequence

import torch
from torch import nn


def _validate_eps(eps: float, name: str = "eps") -> None:
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number.")


def safe_norm(
    x: torch.Tensor,
    dim: int | tuple[int, ...] = -1,
    keepdim: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute sqrt(sum(x²) + eps²) in FP32.

    This smooth norm has an exactly zero derivative at x=0 rather than the
    undefined 0/0 derivative of an unregularized Euclidean norm.
    """
    _validate_eps(eps)
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise TypeError("safe_norm expects a floating-point tensor.")
    xf = x.float()
    return torch.sqrt(torch.sum(xf.square(), dim=dim, keepdim=keepdim) + float(eps) ** 2)


def safe_l2_normalize(
    x: torch.Tensor,
    dim: int | tuple[int, ...] = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """L2-normalize in FP32 while returning the original input dtype."""
    norm = safe_norm(x, dim=dim, keepdim=True, eps=eps)
    return (x.float() / norm).to(dtype=x.dtype)


def safe_arccosh(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Evaluate acosh after moving the domain away from its singular boundary."""
    _validate_eps(eps)
    xf = x.float().clamp_min(1.0 + float(eps))
    return torch.acosh(xf)


def safe_log(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Finite logarithm for positive and zero-valued inputs."""
    _validate_eps(eps)
    return torch.log(x.float().clamp_min(float(eps)))


def safe_exp(x: torch.Tensor, max_val: float = 20.0) -> torch.Tensor:
    """Exponentiate a clipped FP32 input to avoid overflow and underflow."""
    _validate_eps(max_val, "max_val")
    bound = float(max_val)
    return torch.exp(x.float().clamp(min=-bound, max=bound))


def softcap_logits(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Smoothly bound logits to (-cap, cap), returning the input dtype."""
    _validate_eps(cap, "cap")
    cf = float(cap)
    margin = 1e-3 if logits.dtype in (torch.float16, torch.bfloat16) else 1e-6
    unit = torch.tanh(logits.float() / cf).clamp(
        min=-1.0 + margin, max=1.0 - margin
    )
    return (cf * unit).to(dtype=logits.dtype)


def output_z_loss(logits: torch.Tensor, coef: float = 1e-4) -> torch.Tensor:
    """Squared log-partition regularizer for controlling extreme logits."""
    if coef < 0:
        raise ValueError("coef must be non-negative.")
    lse = torch.logsumexp(logits.float(), dim=-1)
    return float(coef) * lse.square().mean()


def smooth_state_ceiling(
    state: torch.Tensor,
    max_norm: float = 32.0,
    dims: int | tuple[int, ...] = (-2, -1),
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply a smooth Frobenius-norm ceiling over selected dimensions.

    The mathematical map has norm M*r/sqrt(r²+M²) < M. A tiny dtype-aware
    safety margin avoids rounding the strict inequality back to M on fp16/bf16.
    """
    _validate_eps(eps)
    if max_norm <= 0:
        raise ValueError("max_norm must be positive.")
    sf = state.float()
    frob_sq = torch.sum(sf.square(), dim=dims, keepdim=True) + float(eps) ** 2
    denominator = torch.sqrt(frob_sq + float(max_norm) ** 2)
    scale = float(max_norm) / denominator
    # Avoid an exactly-M result after finite-precision multiplication/casting.
    margin = 1e-3 if state.dtype in (torch.float16, torch.bfloat16) else 1e-6
    scale = scale * (1.0 - margin)
    return (sf * scale).to(dtype=state.dtype)


def apply_doc_boundary_reset(
    state: torch.Tensor,
    reset_mask: torch.Tensor,
) -> torch.Tensor:
    """Reset each batch member's recurrent state at a document/EOS boundary.

    A [B] mask is reshaped to [B,1,...]; already broadcastable masks are
    accepted. Mask value 1 clears the state, and 0 preserves it.
    """
    if reset_mask.ndim == 1:
        if reset_mask.shape[0] != state.shape[0]:
            raise ValueError("reset_mask batch dimension must match state.")
        reset_mask = reset_mask.reshape(
            state.shape[0], *([1] * (state.ndim - 1))
        )
    try:
        torch.broadcast_shapes(tuple(state.shape), tuple(reset_mask.shape))
    except RuntimeError as exc:
        raise ValueError("reset_mask is not broadcastable to state.") from exc
    mask = reset_mask.to(device=state.device, dtype=torch.float32)
    if not torch.isfinite(mask).all():
        raise ValueError("reset_mask must be finite.")
    if bool(((mask < 0) | (mask > 1)).any()):
        raise ValueError("reset_mask values must lie in [0,1].")
    return (state.float() * (1.0 - mask)).to(dtype=state.dtype)


class ProgressiveReZeroGate(nn.Module):
    """Learnable zero-start residual gate controlled by an external curriculum."""

    def __init__(
        self,
        dim: int | None = None,
        init_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if dim is not None and dim < 1:
            raise ValueError("dim must be positive when supplied.")
        shape = () if dim is None else (int(dim),)
        self.alpha_raw = nn.Parameter(torch.full(shape, float(init_alpha)))

    def forward(
        self,
        base_x: torch.Tensor,
        mod_delta: torch.Tensor,
        schedule_scale: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        if base_x.shape != mod_delta.shape:
            raise ValueError("base_x and mod_delta must have identical shapes.")
        schedule = torch.as_tensor(
            schedule_scale, device=base_x.device, dtype=torch.float32
        )
        if not torch.isfinite(schedule).all() or bool(((schedule < 0) | (schedule > 1)).any()):
            raise ValueError("schedule_scale must be finite and in [0,1].")
        gate = torch.tanh(self.alpha_raw.float()) * schedule
        return base_x + (gate.to(base_x.dtype) * mod_delta)
