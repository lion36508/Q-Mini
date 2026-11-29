"""Event-sparse gated FFNs and auxiliary-loss-free shared/routed MoE."""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn
import torch.nn.functional as F

from .hyper_connect import apply_linear, make_linear, make_norm


class EventSparseReLU2FFN(nn.Module):
    """Top-k ReLU-squared FFN with a straight-through sparse activation mask."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        sparsity: float = 0.70,
        linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
        norm_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_hidden < 1 or not 0.0 <= sparsity < 1.0:
            raise ValueError("Invalid FFN dimensions or sparsity.")
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden)
        self.sparsity = float(sparsity)
        self.input_norm = make_norm(d_model, norm_cls)
        self.gate = make_linear(d_model, d_hidden, linear_cls)
        self.up = make_linear(d_model, d_hidden, linear_cls)
        self.sub_norm = make_norm(d_hidden, norm_cls)
        self.down = make_linear(d_hidden, d_model, linear_cls)
        self.last_sparsity = 0.0

    def forward(self, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError("FFN input must end in d_model.")
        normalized = self.input_norm(x)
        gate = F.relu(apply_linear(self.gate, normalized, alpha)).square()
        active = max(1, int(math.floor((1.0 - self.sparsity) * self.d_hidden)))
        indices = torch.topk(gate.abs(), k=active, dim=-1, sorted=False).indices
        mask = torch.zeros_like(gate).scatter_(-1, indices, 1.0)
        sparse_gate = gate + ((gate * mask) - gate).detach()
        self.last_sparsity = float((sparse_gate.detach() == 0).float().mean().item())
        hidden = sparse_gate * apply_linear(self.up, normalized, alpha)
        hidden = self.sub_norm(hidden)
        return apply_linear(self.down, hidden, alpha)


class SinkhornSharedRoutedMoE(nn.Module):
    """Always-on shared FFN plus top-k expert routing with adaptive load bias.

    Sinkhorn balancing is a soft transport relaxation. After top-k truncation,
    exact equal expert load is not guaranteed; the controller bias provides a
    local load-balancing feedback signal without an auxiliary loss.
    """

    def __init__(
        self,
        d_model: int,
        d_shared: int,
        d_expert: int,
        n_routed: int = 0,
        top_k: int = 2,
        sparsity: float = 0.70,
        tau_s: float = 0.35,
        bias_lr: float = 1e-3,
        bias_max: float = 2.0,
        linear_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
        norm_cls: type[nn.Module] | Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if min(d_model, d_shared, d_expert) < 1:
            raise ValueError("MoE dimensions must be positive.")
        if n_routed < 0 or tau_s <= 0 or bias_lr < 0 or bias_max <= 0:
            raise ValueError("Invalid MoE routing parameters.")
        if n_routed and not 1 <= top_k <= n_routed:
            raise ValueError("top_k must be in [1, n_routed].")
        self.d_model = int(d_model)
        self.n_routed = int(n_routed)
        self.top_k = int(top_k if n_routed else 0)
        self.tau_s = float(tau_s)
        self.bias_lr = float(bias_lr)
        self.bias_max = float(bias_max)
        self.shared = EventSparseReLU2FFN(
            d_model, d_shared, sparsity, linear_cls, norm_cls
        )
        if n_routed:
            self.router_norm = make_norm(d_model, norm_cls)
            self.router = make_linear(d_model, n_routed, linear_cls)
            self.experts = nn.ModuleList([
                EventSparseReLU2FFN(
                    d_model, d_expert, sparsity, linear_cls, norm_cls
                )
                for _ in range(n_routed)
            ])
            self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        else:
            self.router_norm = None
            self.router = None
            self.experts = nn.ModuleList()
            self.register_buffer("expert_bias", torch.empty(0, dtype=torch.float32))
        self.last_expert_load = torch.empty(0)
        self.last_sparsity = 0.0

    @staticmethod
    def _sinkhorn(logits: torch.Tensor, temperature: float, iterations: int = 12) -> torch.Tensor:
        """Approximate balanced transport with FP32 alternating row/column scaling."""
        z = logits.float()
        n_tokens, n_experts = z.shape
        if n_tokens == 0:
            return z
        matrix = torch.exp((z - z.amax(dim=-1, keepdim=True)) / temperature).clamp_min(1e-20)
        target_column_mass = float(n_tokens) / float(n_experts)
        for _ in range(iterations):
            matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            matrix = matrix * (
                target_column_mass
                / matrix.sum(dim=0, keepdim=True).clamp_min(1e-12)
            )
        # Row-normalize for valid per-token gates after the finite transport solve.
        return matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.no_grad()
    def update_load_bias(self, expert_load: torch.Tensor) -> None:
        """Update future routing bias from normalized assignment fractions."""
        if self.n_routed == 0:
            return
        if expert_load.shape != (self.n_routed,):
            raise ValueError("expert_load must have shape [n_routed].")
        load = expert_load.detach().to(
            device=self.expert_bias.device, dtype=torch.float32
        )
        if not bool(torch.isfinite(load).all()) or bool((load < 0).any()):
            raise ValueError("expert_load must contain finite non-negative values.")
        if not torch.isclose(load.sum(), load.new_tensor(1.0), atol=1e-4, rtol=1e-4):
            raise ValueError("expert_load must sum to 1.0.")
        target = 1.0 / float(self.n_routed)
        self.expert_bias.add_(self.bias_lr * torch.sign(target - load))
        self.expert_bias.clamp_(-self.bias_max, self.bias_max)

    def forward(self, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        if x.ndim not in (2, 3) or x.shape[-1] != self.d_model:
            raise ValueError("MoE input must have shape [N,D] or [B,T,D].")
        shared_output = self.shared(x, alpha)
        self.last_sparsity = self.shared.last_sparsity
        if self.n_routed == 0:
            self.last_expert_load = x.new_empty((0,), dtype=torch.float32)
            return shared_output

        flat = x.reshape(-1, self.d_model)
        logits = apply_linear(
            self.router,
            self.router_norm(flat),  # type: ignore[arg-type]
            alpha,
        ).float()
        # Token-local routing is required for causal language modeling.
        # A sequence-global Sinkhorn solve couples each token to future tokens
        # through the column constraints, even when the FFN itself is causal.
        # Load feedback is applied only after this forward to affect later calls.
        transport = torch.softmax(logits / self.tau_s, dim=-1)
        selection_scores = transport + self.expert_bias.to(transport.device).unsqueeze(0)
        selected = torch.topk(selection_scores, self.top_k, dim=-1).indices
        selected_weights = transport.gather(1, selected)
        selected_weights = selected_weights / selected_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)

        n_tokens = flat.shape[0]
        routed_output = torch.zeros_like(flat)
        assignment_counts = torch.zeros(
            self.n_routed, device=x.device, dtype=torch.float32
        )
        for expert_index, expert in enumerate(self.experts):
            token_rows, slots = torch.where(selected == expert_index)
            if token_rows.numel() == 0:
                continue
            expert_input = flat.index_select(0, token_rows)
            expert_output = expert(expert_input, alpha)
            gate = selected_weights[token_rows, slots].to(expert_output.dtype)
            routed_output = routed_output.index_add(
                0, token_rows, expert_output * gate.unsqueeze(-1)
            )
            assignment_counts[expert_index] = float(token_rows.numel())

        load = assignment_counts / max(1, n_tokens * self.top_k)
        self.last_expert_load = load.detach()
        if self.training and self.bias_lr > 0:
            self.update_load_bias(load)
        return shared_output + routed_output.reshape_as(x)
