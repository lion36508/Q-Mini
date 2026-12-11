"""Strictly causal lagged-EMA Sinkhorn routing.

Unlike sequence-global Sinkhorn normalization, every token's route depends only
on its own logits and load information available before that token. The
functional state API also makes chunked T=1 decoding equivalent to a single
causal sequence pass when callers carry CausalRouterState between chunks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class CausalRouterState:
    """Causal load state to carry between sequential chunks/documents."""

    ema_col_load: torch.Tensor
    previous_step_load: torch.Tensor | None = None

    def detach(self) -> "CausalRouterState":
        return CausalRouterState(
            self.ema_col_load.detach(),
            None if self.previous_step_load is None else self.previous_step_load.detach(),
        )


class CausalRoutingOutput(NamedTuple):
    """Routing tensors plus the next state required for streaming parity."""

    weights: torch.Tensor
    selected_experts: torch.Tensor
    dense_weights: torch.Tensor
    raw_probabilities: torch.Tensor
    causal_load: torch.Tensor
    expert_load: torch.Tensor
    next_state: CausalRouterState


class _AlphaLinear(nn.Linear):
    """Default projection accepting the optional liquid-linear alpha argument."""

    def forward(self, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        del alpha
        return F.linear(x, self.weight, self.bias)


class CausalSinkhornRouter(nn.Module):
    """Token-causal top-k router with lagged load balancing and ALF-LB bias.

    Input to forward is hidden state [B,T,D]; forward_logits accepts precomputed
    router logits [B,T,E]. To continue autoregressive decoding, pass the
    previous output's next_state to the next chunk. Call reset_stream_state
    between unrelated documents/streams.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int = 2,
        tau_s: float = 0.35,
        rho_c: float = 0.95,
        gamma_b: float = 1e-3,
        bias_max: float = 2.0,
        eps: float = 1e-8,
        linear_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_experts < 1:
            raise ValueError("d_model and n_experts must be positive.")
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be in [1, n_experts].")
        if tau_s <= 0 or not 0.0 <= rho_c < 1.0:
            raise ValueError("tau_s must be positive and rho_c must be in [0,1).")
        if gamma_b < 0 or bias_max <= 0 or eps <= 0:
            raise ValueError("Invalid bias update or epsilon parameters.")
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.tau_s = float(tau_s)
        self.rho_c = float(rho_c)
        self.gamma_b = float(gamma_b)
        self.bias_max = float(bias_max)
        self.eps = float(eps)

        projection_cls = linear_cls or _AlphaLinear
        try:
            self.router = projection_cls(d_model, n_experts, bias=True)
        except TypeError:
            self.router = projection_cls(d_model, n_experts)
        if not isinstance(self.router, nn.Module):
            raise TypeError("linear_cls must construct a torch.nn.Module.")

        uniform = torch.full((n_experts,), 1.0 / n_experts, dtype=torch.float32)
        self.register_buffer("ema_col_load", uniform.clone())
        self.register_buffer("previous_step_load", uniform.clone())
        self.register_buffer("has_previous_step", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))

    def reset_stream_state(self) -> None:
        """Reset temporal load history at a new document or independent stream."""
        with torch.no_grad():
            self.ema_col_load.fill_(1.0 / self.n_experts)
            self.previous_step_load.fill_(1.0 / self.n_experts)
            self.has_previous_step.fill_(False)

    def get_stream_state(self) -> CausalRouterState:
        """Return a detached state snapshot suitable for sequential decoding."""
        previous = (
            self.previous_step_load.detach().clone()
            if bool(self.has_previous_step)
            else None
        )
        return CausalRouterState(self.ema_col_load.detach().clone(), previous)

    def set_stream_state(self, state: CausalRouterState) -> None:
        """Restore a previously captured streaming state."""
        ema = state.ema_col_load.detach().to(
            device=self.ema_col_load.device, dtype=torch.float32
        )
        if ema.shape != (self.n_experts,):
            raise ValueError("ema_col_load has an incompatible shape.")
        with torch.no_grad():
            self.ema_col_load.copy_(ema)
            if state.previous_step_load is None:
                self.has_previous_step.fill_(False)
                self.previous_step_load.fill_(1.0 / self.n_experts)
            else:
                previous = state.previous_step_load.detach().to(
                    device=self.previous_step_load.device, dtype=torch.float32
                )
                if previous.shape != (self.n_experts,):
                    raise ValueError("previous_step_load has an incompatible shape.")
                self.previous_step_load.copy_(previous)
                self.has_previous_step.fill_(True)

    @torch.no_grad()
    def update_load_bias(self, expert_load: torch.Tensor) -> None:
        """Apply one auxiliary-loss-free load-bias update after a complete batch.

        For chunked T=1 training, aggregate expert_load across the complete
        logical sequence and call this once after the final chunk. This keeps
        route decisions identical to a full T>1 causal pass.
        """
        if expert_load.shape != (self.n_experts,):
            raise ValueError("expert_load has an incompatible shape.")
        if self.gamma_b <= 0:
            return
        load = expert_load.detach().to(
            device=self.expert_bias.device, dtype=torch.float32
        )
        if not bool(torch.isfinite(load).all()) or bool((load < 0).any()):
            raise ValueError("expert_load must contain finite non-negative fractions.")
        if not torch.isclose(load.sum(), load.new_tensor(1.0), atol=1e-4, rtol=1e-4):
            raise ValueError("expert_load fractions must sum to 1.0.")
        # expert_load is normalized by (tokens * top_k), so its entries
        # sum to one. The uniform per-expert target is therefore 1/E,
        # not top_k/E.
        target_load = 1.0 / float(self.n_experts)
        self.expert_bias.add_(self.gamma_b * torch.sign(target_load - load))
        self.expert_bias.clamp_(-self.bias_max, self.bias_max)

    def forward(
        self,
        hidden: torch.Tensor,
        alpha: object = 1.0,
        state: CausalRouterState | None = None,
    ) -> CausalRoutingOutput:
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model:
            raise ValueError("hidden must have shape [B,T,d_model].")
        try:
            logits = self.router(hidden, alpha=alpha)
        except TypeError:
            logits = self.router(hidden)
        return self.forward_logits(logits, state=state)

    def forward_logits(
        self,
        logits: torch.Tensor,
        state: CausalRouterState | None = None,
    ) -> CausalRoutingOutput:
        """Route precomputed [B,T,E] logits without inspecting future tokens."""
        if logits.ndim != 3 or logits.shape[-1] != self.n_experts:
            raise ValueError("logits must have shape [B,T,n_experts].")
        batch, length, _ = logits.shape
        if batch < 1 or length < 1:
            raise ValueError("router requires non-empty batch and sequence dimensions.")

        if state is None:
            ema = self.ema_col_load.detach().clone()
            previous_load = (
                self.previous_step_load.detach().clone()
                if bool(self.has_previous_step) else None
            )
            persist_next_state = True
        else:
            ema = state.ema_col_load.to(
                device=logits.device, dtype=torch.float32
            )
            previous_load = (
                None if state.previous_step_load is None
                else state.previous_step_load.to(device=logits.device, dtype=torch.float32)
            )
            persist_next_state = False
        if ema.shape != (self.n_experts,):
            raise ValueError("CausalRouterState ema_col_load has wrong shape.")
        if previous_load is not None and previous_load.shape != (self.n_experts,):
            raise ValueError("CausalRouterState previous_step_load has wrong shape.")
        if not bool(torch.isfinite(ema).all()) or bool((ema < 0).any()):
            raise ValueError("CausalRouterState ema_col_load must be finite and non-negative.")
        if previous_load is not None and (
            not bool(torch.isfinite(previous_load).all()) or bool((previous_load < 0).any())
        ):
            raise ValueError("CausalRouterState previous_step_load must be finite and non-negative.")
        if not torch.isclose(ema.sum(), ema.new_tensor(1.0), atol=1e-4, rtol=1e-4):
            raise ValueError("CausalRouterState ema_col_load must sum to 1.0.")
        if previous_load is not None and not torch.isclose(
            previous_load.sum(), previous_load.new_tensor(1.0), atol=1e-4, rtol=1e-4
        ):
            raise ValueError("CausalRouterState previous_step_load must sum to 1.0.")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("router logits must be finite.")

        # Token-local normalized affinities. No reduction ever spans time.
        logits32 = logits.float()
        stabilized = (logits32 - logits32.amax(dim=-1, keepdim=True)) / self.tau_s
        p0 = torch.exp(stabilized.clamp(min=-80.0, max=0.0))
        p0 = p0 / p0.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        causal_loads: list[torch.Tensor] = []
        balanced_rows: list[torch.Tensor] = []
        running_ema = ema
        for t in range(length):
            # The lagged load is from t-1 only. At the first step of a fresh
            # stream, the persistent prior is the uniform/EMA initialization.
            if t == 0:
                lagged_load = (
                    previous_load if previous_load is not None else running_ema
                )
            else:
                lagged_load = p0[:, t - 1, :].mean(dim=0)

            causal_load = (
                self.rho_c * running_ema
                + (1.0 - self.rho_c) * lagged_load
            )
            causal_load = causal_load.clamp_min(self.eps)
            causal_loads.append(causal_load)

            q = p0[:, t, :]
            col_factor = (
                (1.0 / self.n_experts) / (causal_load + self.eps)
            ).clamp(min=1e-4, max=1e4)
            for _ in range(3):
                q = q * torch.sqrt(col_factor).unsqueeze(0)
                q = q / q.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            balanced_rows.append(q)
            running_ema = causal_load

        q_balanced = torch.stack(balanced_rows, dim=1)
        causal_history = torch.stack(causal_loads, dim=0).unsqueeze(0)
        if batch > 1:
            causal_history = causal_history.expand(batch, -1, -1)

        # Bias is used for discrete selection only. Mixture magnitudes are
        # gathered from the unbiased balanced probabilities.
        scores = q_balanced + self.expert_bias.float().view(1, 1, -1)
        selected = torch.topk(scores, k=self.top_k, dim=-1).indices
        selected_weights = q_balanced.gather(-1, selected)
        selected_weights = selected_weights / selected_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(self.eps)
        dense_weights = torch.zeros_like(q_balanced).scatter(
            -1, selected, selected_weights
        )

        assignment_counts = torch.bincount(
            selected.reshape(-1), minlength=self.n_experts
        ).to(device=logits.device, dtype=torch.float32)
        expert_load = assignment_counts / float(batch * length * self.top_k)

        next_state = CausalRouterState(
            ema_col_load=running_ema.detach(),
            previous_step_load=p0[:, -1, :].mean(dim=0).detach(),
        )
        if persist_next_state:
            with torch.no_grad():
                self.ema_col_load.copy_(next_state.ema_col_load.to(self.ema_col_load.device))
                self.previous_step_load.copy_(
                    next_state.previous_step_load.to(self.previous_step_load.device)
                )
                self.has_previous_step.fill_(True)

        # Auxiliary-loss-free load-bias update. It changes selection in future
        # forwards only; it never changes the selected tokens' gating weights.
        # A full-sequence training call updates bias once after routing. A
        # one-token streaming call does not update it mid-sequence; chunked
        # callers aggregate load and invoke update_load_bias() at sequence end.
        if self.training and self.gamma_b > 0 and length > 1 and state is None:
            self.update_load_bias(expert_load)

        return CausalRoutingOutput(
            weights=selected_weights,
            selected_experts=selected,
            dense_weights=dense_weights,
            raw_probabilities=p0,
            causal_load=causal_history,
            expert_load=expert_load,
            next_state=next_state,
        )
