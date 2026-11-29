"""Bounded recurrent silent-thinking engine and local sensitivity diagnostics."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .hyper_connect import apply_linear, make_linear, make_norm
from .workspace_bridge import GlobalWorkspaceBridge


def compute_lyapunov_ftle(
    reference: torch.Tensor,
    perturbed: torch.Tensor,
    *,
    eta0: float = 1e-3,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate finite-time local sensitivity and map it to a bounded score.

    This is a local stability diagnostic, not a semantic hallucination detector.
    Norms and logarithms are evaluated in FP32 and reduced over the feature axis.
    """
    if reference.shape != perturbed.shape:
        raise ValueError("reference and perturbed trajectories must have equal shapes.")
    if eta0 <= 0 or steps < 1:
        raise ValueError("eta0 and steps must be positive.")
    distance = torch.linalg.vector_norm(
        (perturbed.float() - reference.float()), ord=2, dim=-1
    )
    ftle = torch.log(distance.clamp_min(1e-12) / (float(eta0) + 1e-8)) / float(steps)
    confidence = torch.sigmoid(-2.0 * ftle).clamp(1e-7, 1.0 - 1e-7)
    return ftle, confidence


class PortHamiltonianField(nn.Module):
    """Low-rank skew rotation plus positive dissipation and bounded input drive.

    J = U_J V_J^T - V_J U_J^T is skew-symmetric. R = D_R D_R^T + gamma I
    is positive definite. The explicit two-stage midpoint update below follows
    the requested midpoint-style discretization; it is not a proof that a
    nonlinear dissipative ODE has an exactly symplectic discrete trajectory.
    """

    def __init__(
        self,
        d_model: int,
        rank_j: int = 16,
        rank_r: int = 16,
        step_size: float = 0.25,
        linear_cls: type[nn.Module] | None = None,
        norm_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if min(d_model, rank_j, rank_r) < 1 or step_size <= 0:
            raise ValueError("Invalid port-Hamiltonian dimensions or step size.")
        self.d_model = int(d_model)
        self.rank_j = int(rank_j)
        self.rank_r = int(rank_r)
        self.step_size = float(step_size)
        self.norm = make_norm(d_model, norm_cls)
        self.U_J = nn.Parameter(torch.empty(d_model, rank_j))
        self.V_J = nn.Parameter(torch.empty(d_model, rank_j))
        self.D_R = nn.Parameter(torch.empty(d_model, rank_r))
        nn.init.normal_(self.U_J, std=0.02 / math.sqrt(rank_j))
        nn.init.normal_(self.V_J, std=0.02 / math.sqrt(rank_j))
        nn.init.normal_(self.D_R, std=0.02 / math.sqrt(rank_r))
        self.gamma_raw = nn.Parameter(torch.tensor(-2.0))
        self.input_projection = make_linear(d_model, d_model, linear_cls)
        self.input_gate = nn.Parameter(torch.tensor(0.1))

    def rotation(self, g: torch.Tensor) -> torch.Tensor:
        vj = self.V_J.to(g.dtype)
        uj = self.U_J.to(g.dtype)
        return (g @ vj) @ uj.transpose(0, 1) - (g @ uj) @ vj.transpose(0, 1)

    def dissipation(self, g: torch.Tensor) -> torch.Tensor:
        d = self.D_R.to(g.dtype)
        gamma = F.softplus(self.gamma_raw.float()) + 1e-3
        return (g @ d) @ d.transpose(0, 1) + gamma.to(g.dtype) * g

    def vector_field(
        self,
        state: torch.Tensor,
        anchor: torch.Tensor,
        alpha: object = 1.0,
    ) -> torch.Tensor:
        g = self.norm(state)
        drive = torch.tanh(apply_linear(self.input_projection, anchor, alpha))
        return self.rotation(g) - self.dissipation(g) + self.input_gate.to(g.dtype) * drive

    def forward(
        self,
        state: torch.Tensor,
        anchor: torch.Tensor,
        alpha: object = 1.0,
    ) -> torch.Tensor:
        if state.shape != anchor.shape or state.shape[-1] != self.d_model:
            raise ValueError("state and anchor must share [B,T,d_model] shape.")
        h = self.step_size
        first = self.vector_field(state, anchor, alpha)
        midpoint = self.norm(state + (0.5 * h) * first)
        middle_field = self.vector_field(midpoint, anchor, alpha)
        return state + h * middle_field


class LoopLoRAGuard(nn.Module):
    """Zero-initialized low-rank refinement adapter used only after hop one."""

    def __init__(
        self,
        d_model: int,
        rank: int = 16,
        linear_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if min(d_model, rank) < 1:
            raise ValueError("d_model and rank must be positive.")
        self.down = make_linear(d_model, rank, linear_cls, bias=False)
        self.up = make_linear(rank, d_model, linear_cls, bias=False)
        self.scale = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.up.weight)
        if getattr(self.up, "bias", None) is not None:
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor, alpha: object = 1.0) -> torch.Tensor:
        return x + self.scale.to(x.dtype) * apply_linear(
            self.up, torch.tanh(apply_linear(self.down, x, alpha)), alpha
        )


class SilentThinkingEngine(nn.Module):
    """Recurrent latent refinement with frozen memory reads and adaptive exit."""

    def __init__(
        self,
        d_model: int,
        max_loops: int = 8,
        tbptt_k: int = 4,
        linear_cls: type[nn.Module] | None = None,
        norm_cls: type[nn.Module] | None = None,
        *,
        alu_callback: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
        halt_prior: float = 0.25,
        kappa_budget: float = 0.25,
        theta_chaos: float = 0.5,
        chaos_eta: float = 1e-3,
        max_state_norm: float | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or max_loops < 1 or tbptt_k < 1:
            raise ValueError("d_model, max_loops and tbptt_k must be positive.")
        if not 0.0 < halt_prior < 1.0 or kappa_budget < 0 or chaos_eta <= 0:
            raise ValueError("Invalid halting or sensitivity parameters.")
        if max_state_norm is not None and max_state_norm <= 0:
            raise ValueError("max_state_norm must be positive.")
        self.d_model = int(d_model)
        self.max_loops = int(max_loops)
        self.tbptt_k = int(tbptt_k)
        self.halt_prior = float(halt_prior)
        self.kappa_budget = float(kappa_budget)
        self.theta_chaos = float(theta_chaos)
        self.chaos_eta = float(chaos_eta)
        # A radial smooth bound prevents repeated residual/input injection from
        # allowing latent magnitude to grow without limit across silent loops.
        self.max_state_norm = (
            float(max_state_norm) if max_state_norm is not None
            else 4.0 * math.sqrt(float(d_model))
        )
        self.alu_callback = alu_callback
        self.norm = make_norm(d_model, norm_cls)
        self.workspace = GlobalWorkspaceBridge(
            d_model, max_modules=4, linear_cls=linear_cls, norm_cls=norm_cls
        )
        self.field = PortHamiltonianField(
            d_model, linear_cls=linear_cls, norm_cls=norm_cls
        )
        self.loop_lora = LoopLoRAGuard(d_model, linear_cls=linear_cls)
        self.tau_projection = make_linear(2 * d_model, d_model, linear_cls)
        self.halt_projection = make_linear(d_model, 1, linear_cls)
        self.uncertainty_projection = make_linear(d_model, 1, linear_cls)
        self.controller_projection = make_linear(d_model, 3, linear_cls)

    @staticmethod
    def _memory_read(
        memory: Any,
        memory_states: Any,
        query: torch.Tensor,
        alpha: object,
    ) -> torch.Tensor | None:
        if memory is None or memory_states is None:
            return None
        if isinstance(memory, (list, tuple)):
            states = memory_states if isinstance(memory_states, (list, tuple)) else [memory_states]
            if len(states) != len(memory):
                raise ValueError("memory and memory_states must have identical lengths.")
            outputs = []
            for module, state in zip(memory, states):
                if state is not None:
                    outputs.append(module.requery_frozen(query, state, alpha=alpha))
            return torch.stack(outputs, dim=0).mean(dim=0) if outputs else None
        return memory.requery_frozen(query, memory_states, alpha=alpha)

    def _one_step(
        self,
        state: torch.Tensor,
        anchor: torch.Tensor,
        memory_read: torch.Tensor | None,
        alu_feedback: torch.Tensor | None,
        loop_index: int,
        alpha: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        workspace, weights = self.workspace(
            [state, anchor, memory_read, alu_feedback], alpha=alpha
        )
        latent = state + workspace
        if loop_index > 1:
            latent = self.loop_lora(latent, alpha)
        candidate = self.field(latent, anchor, alpha)
        tau_input = torch.cat((self.norm(state), self.norm(anchor)), dim=-1)
        tau = 0.05 + 0.90 * torch.sigmoid(
            apply_linear(self.tau_projection, tau_input, alpha).float()
        )
        next_state = (1.0 - tau).to(state.dtype) * state + tau.to(state.dtype) * candidate
        # Smooth radial projection: ||s|| maps to M*tanh(||s||/M) < M.
        # Unlike a hard clamp this remains differentiable at every finite norm.
        state_norm = torch.linalg.vector_norm(next_state.float(), dim=-1, keepdim=True)
        bounded_norm = self.max_state_norm * torch.tanh(
            state_norm / self.max_state_norm
        )
        scale = bounded_norm / state_norm.clamp_min(1e-8)
        next_state = next_state * scale.to(next_state.dtype)
        return next_state, weights

    def forward(
        self,
        anchor: torch.Tensor,
        *,
        memory: Any = None,
        memory_states: Any = None,
        alpha: object = 1.0,
        n_loops: int | None = None,
        detect_chaos: bool = False,
        deterministic: bool | None = None,
        alu_feedback: torch.Tensor | None = None,
        tbptt_k: int | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | int]:
        if anchor.ndim != 3 or anchor.shape[-1] != self.d_model:
            raise ValueError("anchor must have shape [B,T,d_model].")
        if anchor.shape[0] < 1 or anchor.shape[1] < 1:
            raise ValueError("anchor batch and sequence dimensions must be non-empty.")
        if alu_feedback is not None and alu_feedback.shape != anchor.shape:
            raise ValueError("alu_feedback must match anchor shape [B,T,d_model].")
        steps = self.max_loops if n_loops is None else int(n_loops)
        if not 1 <= steps <= self.max_loops:
            raise ValueError("n_loops must be between 1 and max_loops.")
        truncate = self.tbptt_k if tbptt_k is None else int(tbptt_k)
        if truncate < 1:
            raise ValueError("tbptt_k must be positive.")
        deterministic = (not self.training) if deterministic is None else bool(deterministic)
        if deterministic:
            state = torch.zeros_like(anchor)
        elif self.training:
            state = torch.randn_like(anchor) * 0.4
        else:
            state = torch.zeros_like(anchor)

        perturbed_state = None
        if detect_chaos:
            direction = torch.randn_like(state)
            direction = direction / torch.linalg.vector_norm(
                direction.float(), dim=-1, keepdim=True
            ).clamp_min(1e-12).to(direction.dtype)
            perturbed_state = state + self.chaos_eta * direction

        loop_states: list[torch.Tensor] = []
        exit_probabilities: list[torch.Tensor] = []
        survival = torch.ones((*anchor.shape[:2], 1), device=anchor.device, dtype=torch.float32)
        # Halting is token-local. A batch-wide .all() decision lets a future
        # token keep earlier positions thinking for extra iterations.
        active_mask = torch.ones_like(survival, dtype=torch.bool)
        previous_stable: torch.Tensor | None = None
        last_workspace = anchor.new_zeros((*anchor.shape[:2], self.workspace.max_modules), dtype=torch.float32)
        last_controller = anchor.new_zeros((*anchor.shape[:2], 3), dtype=torch.float32)
        last_ftle = anchor.new_zeros(anchor.shape[:2], dtype=torch.float32)
        last_confidence = anchor.new_full(anchor.shape[:2], 0.5, dtype=torch.float32)
        previous_state = state
        used_steps = 0

        for loop_index in range(1, steps + 1):
            hop = self._memory_read(memory, memory_states, state, alpha)
            candidate_state, last_workspace = self._one_step(
                state, anchor, hop, alu_feedback, loop_index, alpha
            )
            state = torch.where(active_mask, candidate_state, state)
            if perturbed_state is not None:
                # The perturbed and reference trajectories use one batched field
                # evaluation. The same frozen retrieval is supplied to both.
                paired_state = torch.cat((previous_state, perturbed_state), dim=0)
                paired_anchor = torch.cat((anchor, anchor), dim=0)
                paired_hop = torch.cat((hop, hop), dim=0) if hop is not None else None
                paired_alu = (
                    torch.cat((alu_feedback, alu_feedback), dim=0)
                    if alu_feedback is not None else None
                )
                paired_next, _ = self._one_step(
                    paired_state, paired_anchor, paired_hop, paired_alu,
                    loop_index, alpha
                )
                candidate_perturbed = paired_next[anchor.shape[0]:]
                perturbed_state = torch.where(
                    active_mask, candidate_perturbed, perturbed_state
                )
                last_ftle, last_confidence = compute_lyapunov_ftle(
                    state, perturbed_state, eta0=self.chaos_eta, steps=loop_index
                )

            normalized = self.norm(state)
            last_controller = torch.softmax(
                apply_linear(self.controller_projection, normalized, alpha).float(),
                dim=-1,
            )
            uncertainty = torch.sigmoid(
                apply_linear(self.uncertainty_projection, normalized, alpha).float()
            ).squeeze(-1)
            residual = torch.linalg.vector_norm(
                (state.float() - previous_state.float()), dim=-1
            ) / torch.linalg.vector_norm(previous_state.float(), dim=-1).clamp_min(1e-6)
            stability_score = uncertainty + 0.5 * residual
            stable_now = stability_score <= self.kappa_budget
            if detect_chaos:
                stable_now = stable_now & (last_ftle <= self.theta_chaos)
            two_step_stable = (
                stable_now if previous_stable is None
                else (stable_now & previous_stable)
            )

            halt_lambda = torch.sigmoid(
                apply_linear(self.halt_projection, normalized, alpha).float()
            ).clamp(1e-6, 1.0 - 1e-6)
            proposed_exit = survival * halt_lambda
            halt_now = (
                active_mask.squeeze(-1)
                & (loop_index >= 2)
                & two_step_stable
                & (not self.training)
            )
            final_step = loop_index == steps
            if final_step:
                # Any probability mass not emitted by prior steps exits now.
                exit_probability = survival
            else:
                # Stable tokens consume their remaining mass and freeze;
                # other tokens continue with the usual PonderNet survival.
                exit_probability = torch.where(
                    halt_now.unsqueeze(-1), survival, proposed_exit
                )
                survival = torch.where(
                    halt_now.unsqueeze(-1),
                    torch.zeros_like(survival),
                    survival * (1.0 - halt_lambda),
                )
            active_mask = active_mask & ~halt_now.unsqueeze(-1)
            exit_probabilities.append(exit_probability.squeeze(-1))

            if self.alu_callback is not None:
                request_alu = last_controller.argmax(dim=-1).eq(1)
                if bool(request_alu.any()):
                    feedback = self.alu_callback(state, last_controller)
                    if isinstance(feedback, torch.Tensor):
                        if feedback.shape != state.shape:
                            raise ValueError("alu_callback tensor output must match state shape.")
                        alu_feedback = feedback
                    elif isinstance(feedback, (tuple, list)) and feedback:
                        if isinstance(feedback[0], torch.Tensor):
                            if feedback[0].shape != state.shape:
                                raise ValueError("alu_callback tensor output must match state shape.")
                            alu_feedback = feedback[0]

            loop_states.append(state)
            used_steps = loop_index
            previous_state = state
            previous_stable = stable_now
            if self.training and loop_index <= steps - truncate:
                previous_state = previous_state.detach()
                # Keep anchor attached so the prelude receives gradients.
                state = state.detach()

            if final_step or not bool(active_mask.any()):
                break

        p_exit = torch.stack(exit_probabilities, dim=-1)
        # At a natural maximum-depth exit, p_exit is exactly normalized by
        # assigning all remaining survival mass to the final executed step.
        p_exit = p_exit / p_exit.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        prior_lambda = self.halt_prior
        prior = torch.tensor(
            [
                (1.0 - prior_lambda) ** i * prior_lambda
                for i in range(max(0, used_steps - 1))
            ] + [(1.0 - prior_lambda) ** (used_steps - 1)],
            device=anchor.device,
            dtype=torch.float32,
        )
        prior = prior / prior.sum().clamp_min(1e-12)
        kl_loss = (
            p_exit * (
                torch.log(p_exit.clamp_min(1e-8))
                - torch.log(prior.view(*([1] * (p_exit.ndim - 1)), -1).clamp_min(1e-8))
            )
        ).sum(dim=-1).mean()
        expected_loops = (
            p_exit * torch.arange(1, used_steps + 1, device=anchor.device, dtype=torch.float32)
        ).sum(dim=-1).mean()
        return {
            "state": state,
            "loop_states": loop_states,
            "p_exit": p_exit,
            "kl_loss": kl_loss,
            "mean_loops": expected_loops,
            "ctrl_probs": last_controller,
            "workspace_weights": last_workspace,
            "lyapunov_ftle": last_ftle if detect_chaos else anchor.new_zeros(anchor.shape[:2], dtype=torch.float32),
            "confidence": last_confidence if detect_chaos else anchor.new_ones(anchor.shape[:2], dtype=torch.float32),
            "uncertainty": uncertainty,
            "steps_used": used_steps,
        }
