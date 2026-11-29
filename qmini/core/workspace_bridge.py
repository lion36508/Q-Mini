"""Sparsemax global-workspace bridge for heterogeneous cognitive modules."""
from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import nn

from .hyper_connect import apply_linear, make_linear, make_norm


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Euclidean projection onto the probability simplex (Martins et al., 2016).

    Computation is performed in FP32. Entries outside the active support are
    exactly zero. The projection is differentiable almost everywhere.
    """
    if logits.ndim == 0:
        raise ValueError("sparsemax expects a tensor with at least one dimension.")
    dim = dim if dim >= 0 else logits.ndim + dim
    if not 0 <= dim < logits.ndim:
        raise IndexError("sparsemax dimension is out of range.")
    z = logits.float()
    z = z - z.amax(dim=dim, keepdim=True)
    sorted_z, _ = torch.sort(z, dim=dim, descending=True)
    cumulative = sorted_z.cumsum(dim=dim)
    k_shape = [1] * z.ndim
    k_shape[dim] = z.shape[dim]
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).view(k_shape)
    support = 1.0 + k * sorted_z > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau_sum = cumulative.gather(dim, (support_size - 1).long())
    tau = (tau_sum - 1.0) / support_size.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


class GlobalWorkspaceBridge(nn.Module):
    """Competitive broadcast over memory, FFN, multi-hop, and optional ALU streams."""

    def __init__(
        self,
        d_model: int,
        max_modules: int = 4,
        tau_gw: float = 0.7,
        linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
        norm_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or max_modules < 1 or tau_gw <= 0:
            raise ValueError("Invalid workspace dimensions or temperature.")
        self.d_model = int(d_model)
        self.max_modules = int(max_modules)
        self.tau_gw = float(tau_gw)
        self.module_norms = nn.ModuleList([
            make_norm(d_model, norm_cls) for _ in range(max_modules)
        ])
        self.module_projections = nn.ModuleList([
            make_linear(d_model, d_model, linear_cls) for _ in range(max_modules)
        ])
        self.score_vectors = nn.Parameter(torch.empty(max_modules, d_model))
        nn.init.normal_(self.score_vectors, mean=0.0, std=d_model ** -0.5)
        self.output_norm = make_norm(d_model, norm_cls)

    def forward(
        self,
        modules: Sequence[torch.Tensor | None],
        alpha: object = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(modules, (list, tuple)) or len(modules) > self.max_modules:
            raise ValueError("modules must be a list/tuple no longer than max_modules.")
        active_indices = [i for i, value in enumerate(modules) if value is not None]
        if not active_indices:
            raise ValueError("GlobalWorkspaceBridge requires at least one active module.")
        reference = modules[active_indices[0]]
        assert reference is not None
        if reference.ndim != 3 or reference.shape[-1] != self.d_model:
            raise ValueError("Workspace modules must have shape [B,T,d_model].")
        normalized: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        projected: list[torch.Tensor] = []
        for index in active_indices:
            module = modules[index]
            assert module is not None
            if module.shape != reference.shape:
                raise ValueError("All active workspace modules must share the same shape.")
            value = self.module_norms[index](module)
            normalized.append(value)
            scores.append(
                (value.float() * self.score_vectors[index].float()).sum(dim=-1)
                / self.tau_gw
            )
            projected.append(apply_linear(self.module_projections[index], value, alpha))
        active_weights = sparsemax(torch.stack(scores, dim=-1), dim=-1)
        active_values = torch.stack(projected, dim=-2)
        fused = torch.sum(active_values.float() * active_weights.unsqueeze(-1), dim=-2)
        output = self.output_norm(fused.to(reference.dtype))
        weights = reference.new_zeros((*reference.shape[:2], self.max_modules), dtype=torch.float32)
        # index_copy preserves gradients from the sparsemax weights.
        weights = weights.index_copy(
            -1,
            torch.tensor(active_indices, device=reference.device, dtype=torch.long),
            active_weights,
        )
        return output, weights
