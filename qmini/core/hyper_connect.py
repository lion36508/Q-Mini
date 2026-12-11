"""Manifold-constrained multi-stream residual connections.

The residual mixing matrix is projected to the Birkhoff polytope by a
log-domain Sinkhorn iteration. A finite number of Sinkhorn steps is an
approximation, not an exact projection; this implementation iterates to a
numerical tolerance and reports a stable, non-negative matrix.
"""
from __future__ import annotations

import inspect
from typing import Callable

import torch
from torch import nn
import torch.nn.functional as F


class _FallbackLiquidLinear(nn.Linear):
    """Standalone linear adapter matching the optional PR-1 call signature."""

    def forward(self, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        del alpha
        return F.linear(x, self.weight, self.bias)


class _FallbackRMSNorm(nn.Module):
    """FP32 RMSNorm fallback used until the optional ops package is available."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if dim < 1 or eps <= 0:
            raise ValueError("dim and eps must be positive.")
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale * self.weight.float()).to(dtype=x.dtype)


def _default_linear_cls():
    try:
        from qmini.ops.quant_5sym import GroupLiquidLinear  # type: ignore
        return GroupLiquidLinear
    except (ImportError, AttributeError):
        return _FallbackLiquidLinear


def _default_norm_cls():
    try:
        from qmini.ops.quant_5sym import RMSNorm  # type: ignore
        return RMSNorm
    except (ImportError, AttributeError):
        return _FallbackRMSNorm


def make_linear(
    in_features: int,
    out_features: int,
    linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    *,
    bias: bool = True,
) -> nn.Module:
    """Build an injected linear, PR-1 GroupLiquidLinear, or local fallback."""
    cls = linear_cls or _default_linear_cls()
    if cls is _FallbackLiquidLinear:
        return cls(in_features, out_features, bias=bias)
    try:
        signature = inspect.signature(cls)
        kwargs: dict[str, object] = {}
        if "bias" in signature.parameters:
            kwargs["bias"] = bias
        if "group_size" in signature.parameters:
            kwargs["group_size"] = max(1, min(64, in_features))
        module = cls(in_features, out_features, **kwargs)
    except (TypeError, ValueError):
        try:
            module = cls(in_features, out_features, bias=bias)
        except TypeError:
            module = cls(in_features, out_features)
    if not isinstance(module, nn.Module):
        raise TypeError("linear_cls must construct a torch.nn.Module.")
    return module


def make_norm(
    dim: int,
    norm_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    *,
    eps: float = 1e-5,
) -> nn.Module:
    """Build an injected norm, PR-1 RMSNorm, or local FP32 fallback."""
    cls = norm_cls or _default_norm_cls()
    try:
        module = cls(dim, eps=eps)
    except TypeError:
        module = cls(dim)
    if not isinstance(module, nn.Module):
        raise TypeError("norm_cls must construct a torch.nn.Module.")
    return module


def apply_linear(module: nn.Module, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
    """Call alpha-aware projectors and fall back to ordinary nn.Linear."""
    try:
        return module(x, alpha=alpha)  # type: ignore[call-arg]
    except TypeError:
        return module(x)  # type: ignore[call-arg]


def project_birkhoff(
    logits: torch.Tensor,
    *,
    temperature: float = 0.5,
    eps: float = 1e-8,
    max_iter: int = 64,
    tolerance: float = 1e-6,
) -> torch.Tensor:
    """Log-domain Sinkhorn projection to a numerically doubly-stochastic matrix.

    For positive matrices, the converged Sinkhorn scaling is doubly stochastic.
    Finite iterations only approximate that limit, so we use a residual-based
    stopping rule (up to max_iter) rather than claiming three steps are exact.
    The returned tensor is FP32 for stability.
    """
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError("Birkhoff projection expects square [..., n, n] logits.")
    if temperature <= 0 or eps <= 0 or max_iter < 1 or tolerance <= 0:
        raise ValueError("Invalid Sinkhorn temperature, epsilon, iterations, or tolerance.")
    n = logits.shape[-1]
    if n == 1:
        return torch.ones_like(logits, dtype=torch.float32)
    z = logits.float()
    log_m = (z - z.amax(dim=(-2, -1), keepdim=True)) / float(temperature)
    log_m = log_m.clamp(min=-80.0, max=80.0)
    for _ in range(max_iter):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    matrix = torch.exp(log_m)
    # Refine each [...]-indexed matrix independently. A single max() across
    # batch/time would make one difficult future token decide whether every
    # earlier token receives extra Sinkhorn iterations.
    threshold = max(float(tolerance), 1e-5)
    for _ in range(64):
        row_error = (matrix.sum(dim=-1) - 1.0).abs().amax(dim=-1)
        col_error = (matrix.sum(dim=-2) - 1.0).abs().amax(dim=-1)
        needs_refine = torch.maximum(row_error, col_error) > threshold
        if not bool(needs_refine.any()):
            break
        corrected = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(eps)
        corrected = corrected / corrected.sum(dim=-2, keepdim=True).clamp_min(eps)
        matrix = torch.where(needs_refine.unsqueeze(-1).unsqueeze(-1), corrected, matrix)
    return matrix.clamp_min(0.0)


class StreamExpand(nn.Module):
    """Expand [B,T,D] into n_s identical cognitive streams."""

    def __init__(self, n_s: int = 4) -> None:
        super().__init__()
        if n_s < 1:
            raise ValueError("n_s must be positive.")
        self.n_s = int(n_s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("StreamExpand expects [batch, sequence, features].")
        return x.unsqueeze(2).expand(*x.shape[:2], self.n_s, x.shape[-1]).contiguous()


class StreamCollapse(nn.Module):
    """Learned convex collapse from [B,T,S,D] to [B,T,D]."""

    def __init__(
        self,
        d_model: int,
        n_s: int = 4,
        linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_s < 1:
            raise ValueError("d_model and n_s must be positive.")
        self.n_s = int(n_s)
        self.score = make_linear(d_model, 1, linear_cls, bias=True)
        self.logits = nn.Parameter(torch.zeros(n_s))

    def forward(self, streams: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        if streams.ndim != 4 or streams.shape[2] != self.n_s:
            raise ValueError("StreamCollapse expects [B,T,n_s,D].")
        learned = self.logits.float().view(1, 1, self.n_s)
        projected = apply_linear(self.score, streams, alpha).squeeze(-1).float()
        weights = torch.softmax(projected + learned, dim=2).to(streams.dtype)
        return torch.sum(weights.unsqueeze(-1) * streams, dim=2)


class ManifoldHyperConnections(nn.Module):
    """Four-stream residual highway with Birkhoff-constrained stream mixing."""

    def __init__(
        self,
        d_model: int,
        n_streams: int = 4,
        linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
        norm_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
        *,
        sinkhorn_iterations: int = 64,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_streams < 1:
            raise ValueError("d_model and n_streams must be positive.")
        self.d_model = int(d_model)
        self.n_streams = int(n_streams)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.summary_norm = make_norm(d_model, norm_cls)
        self.residual_logits = make_linear(d_model, n_streams * n_streams, linear_cls)
        self.pre_logits = make_linear(d_model, n_streams, linear_cls)
        self.post_logits = make_linear(d_model, n_streams, linear_cls)
        self.residual_bias = nn.Parameter(3.0 * torch.eye(n_streams))
        self.pre_bias = nn.Parameter(torch.zeros(n_streams))
        self.post_bias = nn.Parameter(torch.full((n_streams,), -2.0))
        self.alpha_res = nn.Parameter(torch.tensor(0.05))

    def mixing_matrix(self, streams: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        if streams.ndim != 4 or streams.shape[2] != self.n_streams:
            raise ValueError("mHC expects streams shaped [B,T,n_streams,D].")
        mean_stream = streams.float().mean(dim=2).to(streams.dtype)
        summary = self.summary_norm(mean_stream)
        raw = apply_linear(self.residual_logits, summary, alpha)
        raw = self.alpha_res.to(raw.dtype) * raw.reshape(
            *streams.shape[:2], self.n_streams, self.n_streams
        ) + self.residual_bias.to(raw.dtype)
        return project_birkhoff(
            raw,
            max_iter=self.sinkhorn_iterations,
            tolerance=1e-6,
        )

    def forward(
        self,
        streams: torch.Tensor,
        sublayer: Callable[[torch.Tensor], torch.Tensor],
        alpha: object = 1.0,
        *,
        return_diagnostics: bool = False,
    ):
        if streams.ndim != 4 or streams.shape[2] != self.n_streams:
            raise ValueError("mHC expects [B,T,n_streams,D].")
        if streams.shape[-1] != self.d_model:
            raise ValueError("mHC feature width does not match d_model.")
        summary = self.summary_norm(streams.float().mean(dim=2).to(streams.dtype))
        pre = torch.softmax(
            apply_linear(self.pre_logits, summary, alpha).float()
            + self.pre_bias.float(),
            dim=-1,
        ).to(streams.dtype)
        sublayer_input = torch.sum(pre.unsqueeze(-1) * streams, dim=2)
        sublayer_output = sublayer(sublayer_input)
        if sublayer_output.shape != sublayer_input.shape:
            raise ValueError("mHC sublayer must preserve [B,T,D] shape.")
        post = 2.0 * torch.sigmoid(
            apply_linear(self.post_logits, summary, alpha).float()
            + self.post_bias.float()
        ).to(streams.dtype)
        mix = self.mixing_matrix(streams, alpha).to(streams.dtype)
        mixed = torch.einsum("btij,btjd->btid", mix, streams)
        result = mixed + post.unsqueeze(-1) * sublayer_output.unsqueeze(2)
        if return_diagnostics:
            return result, {
                "residual_mix": mix,
                "pre_weights": pre,
                "post_gates": post,
            }
        return result


# Backwards-friendly descriptive alias.
ManifoldConstrainedHyperConnections = ManifoldHyperConnections
