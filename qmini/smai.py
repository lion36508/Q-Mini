from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import torch
import torch.nn as nn


def _finite_tensor(name: str, value: torch.Tensor) -> None:
    if not torch.is_tensor(value) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor.")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values.")


def wasserstein2_diagonal_gaussian_squared(
    mean_a: torch.Tensor,
    std_a: torch.Tensor,
    mean_b: torch.Tensor,
    std_b: torch.Tensor,
) -> torch.Tensor:
    """Squared W2 distance between diagonal-covariance Gaussian distributions.

    For diagonal Gaussians this is
        ||mu_a - mu_b||^2 + ||sigma_a - sigma_b||^2.
    The last dimension is the event dimension; leading dimensions broadcast.
    Inputs are standard deviations (not variances) and must be strictly positive.
    """
    for name, value in (
        ("mean_a", mean_a), ("std_a", std_a),
        ("mean_b", mean_b), ("std_b", std_b),
    ):
        _finite_tensor(name, value)
    if mean_a.shape != std_a.shape or mean_b.shape != std_b.shape:
        raise ValueError("Each Gaussian mean and standard deviation must have matching shapes.")
    if mean_a.shape[-1] < 1 or mean_b.shape[-1] != mean_a.shape[-1]:
        raise ValueError("Gaussian event dimensions must be equal and non-empty.")
    if bool((std_a <= 0).any()) or bool((std_b <= 0).any()):
        raise ValueError("Gaussian standard deviations must be strictly positive.")
    mean_delta = mean_a.float() - mean_b.float()
    std_delta = std_a.float() - std_b.float()
    return mean_delta.square().sum(dim=-1) + std_delta.square().sum(dim=-1)


class ProjectedMetriplecticCell(nn.Module):
    """Low-rank projected metriplectic-style dynamics for latent vectors.

    E(x)=1/2||W_E x||^2 and S(x)=1/2||W_S x||^2 define explicit differentiable
    quadratic potentials. The reversible operator is represented by a low-rank
    skew action and projected orthogonally to grad(S). The dissipative operator
    is B B^T projected orthogonally to grad(E).

    Consequently, in exact arithmetic the instantaneous vector field obeys:
        grad(E) dot dz/dt = 0
        grad(S) dot dz/dt >= 0

    Important scope limit: the state-dependent projected skew operator is
    antisymmetric and satisfies the degeneracy constraint, but this module does
    not certify the Jacobi identity for a general Poisson bracket. The explicit
    Euler update is also not an exactly energy-preserving time integrator.
    """
    def __init__(
        self,
        d_model: int,
        rank: int = 8,
        step_size: float = 0.05,
        max_flow_norm: float = 2.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 2:
            raise ValueError("d_model must be an integer >= 2.")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= d_model:
            raise ValueError("rank must be an integer in [1, d_model].")
        if not math.isfinite(float(step_size)) or step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        if not math.isfinite(float(max_flow_norm)) or max_flow_norm <= 0:
            raise ValueError("max_flow_norm must be finite and positive.")
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive.")

        self.d_model = d_model
        self.rank = rank
        self.step_size = float(step_size)
        self.max_flow_norm = float(max_flow_norm)
        self.eps = float(eps)

        self.energy_factor = nn.Parameter(torch.empty(rank, d_model))
        self.entropy_factor = nn.Parameter(torch.empty(rank, d_model))
        self.skew_u = nn.Parameter(torch.empty(d_model, rank))
        self.skew_v = nn.Parameter(torch.empty(d_model, rank))
        self.dissipation_factor = nn.Parameter(torch.empty(d_model, rank))
        for parameter in (
            self.energy_factor, self.entropy_factor,
            self.skew_u, self.skew_v, self.dissipation_factor,
        ):
            nn.init.orthogonal_(parameter)

    @staticmethod
    def _project_orthogonal(value: torch.Tensor, normal: torch.Tensor, eps: float) -> torch.Tensor:
        denom = normal.square().sum(dim=-1, keepdim=True).clamp_min(eps)
        coefficient = (value * normal).sum(dim=-1, keepdim=True) / denom
        return value - coefficient * normal

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ):
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError("Metriplectic input must have shape [..., d_model].")
        _finite_tensor("x", x)
        work = x.float()

        # Exact gradients of the two quadratic potentials.
        energy_features = torch.nn.functional.linear(work, self.energy_factor.float())
        entropy_features = torch.nn.functional.linear(work, self.entropy_factor.float())
        grad_energy = torch.nn.functional.linear(
            energy_features, self.energy_factor.float().transpose(0, 1)
        )
        grad_entropy = torch.nn.functional.linear(
            entropy_features, self.entropy_factor.float().transpose(0, 1)
        )
        energy = 0.5 * energy_features.square().sum(dim=-1)
        entropy = 0.5 * entropy_features.square().sum(dim=-1)

        # L = P_S A P_S, where A^T=-A and P_S is an orthogonal projection.
        reversible_input = self._project_orthogonal(
            grad_energy, grad_entropy, self.eps
        )
        skew_u = self.skew_u.float()
        skew_v = self.skew_v.float()
        reversible = (
            (reversible_input @ skew_v) @ skew_u.transpose(0, 1)
            - (reversible_input @ skew_u) @ skew_v.transpose(0, 1)
        )
        reversible = self._project_orthogonal(
            reversible, grad_entropy, self.eps
        )

        # M = P_E B B^T P_E is symmetric positive semidefinite and M grad(E)=0.
        dissipative_input = self._project_orthogonal(
            grad_entropy, grad_energy, self.eps
        )
        factor = self.dissipation_factor.float()
        dissipative = (dissipative_input @ factor) @ factor.transpose(0, 1)
        dissipative = self._project_orthogonal(
            dissipative, grad_energy, self.eps
        )

        flow = reversible + dissipative
        flow_norm = flow.norm(dim=-1, keepdim=True)
        flow_scale = (self.max_flow_norm / flow_norm.clamp_min(self.eps)).clamp(max=1.0)
        flow = flow * flow_scale
        updated = work + self.step_size * flow

        energy_rate = (grad_energy * flow).sum(dim=-1)
        entropy_rate = (grad_entropy * flow).sum(dim=-1)
        l_grad_s = self._project_orthogonal(
            self._project_orthogonal(grad_entropy, grad_entropy, self.eps)
            @ skew_v @ skew_u.transpose(0, 1)
            - self._project_orthogonal(grad_entropy, grad_entropy, self.eps)
            @ skew_u @ skew_v.transpose(0, 1),
            grad_entropy,
            self.eps,
        )
        p_e_grad_e = self._project_orthogonal(
            grad_energy, grad_energy, self.eps
        )
        m_grad_e = (
            (p_e_grad_e @ factor) @ factor.transpose(0, 1)
        )
        m_grad_e = self._project_orthogonal(
            m_grad_e, grad_energy, self.eps
        )

        if not return_diagnostics:
            return updated.to(dtype=x.dtype)
        diagnostics = {
            "energy": energy,
            "entropy": entropy,
            "energy_rate": energy_rate,
            "entropy_rate": entropy_rate,
            "flow_norm": flow_norm.squeeze(-1),
            "L_grad_entropy_norm": l_grad_s.norm(dim=-1),
            "M_grad_energy_norm": m_grad_e.norm(dim=-1),
        }
        return updated.to(dtype=x.dtype), diagnostics


class DiscreteActiveInferencePlanner(nn.Module):
    """Finite-state expected-free-energy policy evaluator.

    Inputs are explicit generative-model probabilities:
      belief:             [batch, states]
      transition:         [actions, states, next_states]
      observation_model:  [actions, next_states, observations]
      preferences:        [observations] or [batch, observations]

    The score combines preference risk (KL), observation ambiguity, and expected
    information gain. It does not infer the transition/likelihood model from text.
    """
    def __init__(self, epistemic_weight: float = 1.0, eps: float = 1e-8) -> None:
        super().__init__()
        if not math.isfinite(float(epistemic_weight)) or epistemic_weight < 0:
            raise ValueError("epistemic_weight must be finite and non-negative.")
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        self.epistemic_weight = float(epistemic_weight)
        self.eps = float(eps)

    def forward(
        self,
        belief: torch.Tensor,
        transition: torch.Tensor,
        observation_model: torch.Tensor,
        preferences: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        for name, value in (
            ("belief", belief), ("transition", transition),
            ("observation_model", observation_model), ("preferences", preferences),
        ):
            _finite_tensor(name, value)
        if belief.ndim != 2 or belief.shape[-1] < 2:
            raise ValueError("belief must have shape [batch, states>=2].")
        if transition.ndim != 3:
            raise ValueError("transition must have shape [actions, states, next_states].")
        if observation_model.ndim != 3:
            raise ValueError("observation_model must have shape [actions, next_states, observations].")
        batch, states = belief.shape
        actions, states_in, next_states = transition.shape
        if states_in != states or next_states != states or actions < 1:
            raise ValueError("transition dimensions do not match belief/state counts.")
        if observation_model.shape[:2] != (actions, states) or observation_model.shape[-1] < 2:
            raise ValueError("observation_model dimensions do not match transition/action counts.")
        if preferences.ndim not in (1, 2):
            raise ValueError("preferences must be [observations] or [batch, observations].")
        if preferences.shape[-1] != observation_model.shape[-1]:
            raise ValueError("preferences observation dimension does not match observation_model.")
        if preferences.ndim == 2 and preferences.shape[0] != batch:
            raise ValueError("Batched preferences must match the belief batch size.")

        belief = belief.float()
        transition = transition.float()
        observation_model = observation_model.float()
        preferences = preferences.float()
        if any(bool((value < 0).any()) for value in (belief, transition, observation_model, preferences)):
            raise ValueError("Belief, transition, likelihood and preference probabilities must be non-negative.")
        if not torch.allclose(belief.sum(-1), torch.ones(batch, device=belief.device), atol=1e-5, rtol=1e-5):
            raise ValueError("Each belief row must sum to one.")
        if not torch.allclose(transition.sum(-1), torch.ones(actions, states, device=belief.device), atol=1e-5, rtol=1e-5):
            raise ValueError("Each transition row must sum to one.")
        if not torch.allclose(observation_model.sum(-1), torch.ones(actions, states, device=belief.device), atol=1e-5, rtol=1e-5):
            raise ValueError("Each observation-likelihood row must sum to one.")

        if preferences.ndim == 1:
            preferences = preferences.unsqueeze(0).expand(batch, -1)
        preference_mass = preferences.sum(-1, keepdim=True)
        if bool((preference_mass <= self.eps).any()):
            raise ValueError("Each preference distribution must have positive mass.")
        preferences = preferences / preference_mass

        q_next = torch.einsum("bs,asj->baj", belief, transition)
        predicted_observations = torch.einsum(
            "baj,ajo->bao", q_next, observation_model
        )
        log_predicted = torch.log(predicted_observations.clamp_min(self.eps))
        log_preferences = torch.log(preferences.clamp_min(self.eps)).unsqueeze(1)
        risk = (
            predicted_observations * (log_predicted - log_preferences)
        ).sum(dim=-1)

        observation_entropy = -(
            observation_model
            * torch.log(observation_model.clamp_min(self.eps))
        ).sum(dim=-1)
        ambiguity = (q_next * observation_entropy.unsqueeze(0)).sum(dim=-1)

        # Posterior q(s'|o,a) computed with Bayes' rule.
        joint = q_next.unsqueeze(-1) * observation_model.unsqueeze(0)
        posterior = joint / predicted_observations.unsqueeze(-2).clamp_min(self.eps)
        posterior_entropy = -(
            posterior * torch.log(posterior.clamp_min(self.eps))
        ).sum(dim=-2)
        expected_posterior_entropy = (
            predicted_observations * posterior_entropy
        ).sum(dim=-1)
        next_entropy = -(
            q_next * torch.log(q_next.clamp_min(self.eps))
        ).sum(dim=-1)
        information_gain = (next_entropy - expected_posterior_entropy).clamp_min(0.0)

        expected_free_energy = (
            risk + ambiguity - self.epistemic_weight * information_gain
        )
        return {
            "expected_free_energy": expected_free_energy,
            "risk": risk,
            "ambiguity": ambiguity,
            "information_gain": information_gain,
            "predicted_state": q_next,
            "predicted_observation": predicted_observations,
            "action": expected_free_energy.argmin(dim=-1),
        }


@dataclass(frozen=True)
class SafetyFilterResult:
    action: torch.Tensor
    feasible: bool
    active_constraints: tuple[int, ...]
    max_violation: float
    objective: float


class ControlBarrierSafetyFilter:
    """Exact Euclidean projection QP for small linear control-barrier systems.

    Solves min_u 0.5||u-u_nom||^2 subject to A u >= b by enumerating independent
    active sets. This is intended for small action dimensions/constraint counts;
    it is not a scalable general-purpose QP solver.
    """
    def __init__(
        self,
        *,
        max_action_dim: int = 8,
        max_constraints: int = 12,
        tolerance: float = 1e-7,
    ) -> None:
        if isinstance(max_action_dim, bool) or not isinstance(max_action_dim, int) or max_action_dim < 1:
            raise ValueError("max_action_dim must be a positive integer.")
        if isinstance(max_constraints, bool) or not isinstance(max_constraints, int) or max_constraints < 1:
            raise ValueError("max_constraints must be a positive integer.")
        if not math.isfinite(float(tolerance)) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive.")
        self.max_action_dim = max_action_dim
        self.max_constraints = max_constraints
        self.tolerance = float(tolerance)

    def project(
        self,
        nominal_action: torch.Tensor,
        coefficients: torch.Tensor,
        lower_bounds: torch.Tensor,
    ) -> SafetyFilterResult:
        _finite_tensor("nominal_action", nominal_action)
        _finite_tensor("coefficients", coefficients)
        _finite_tensor("lower_bounds", lower_bounds)
        if nominal_action.ndim != 1 or nominal_action.numel() < 1:
            raise ValueError("nominal_action must have shape [action_dim].")
        if coefficients.ndim != 2 or coefficients.shape[1] != nominal_action.numel():
            raise ValueError("coefficients must have shape [constraints, action_dim].")
        if lower_bounds.ndim != 1 or lower_bounds.shape[0] != coefficients.shape[0]:
            raise ValueError("lower_bounds must have shape [constraints].")
        action_dim = nominal_action.numel()
        count = coefficients.shape[0]
        if action_dim > self.max_action_dim or count > self.max_constraints:
            raise ValueError("QP size exceeds the configured safety-filter limits.")
        if count == 0:
            return SafetyFilterResult(nominal_action.clone(), True, (), 0.0, 0.0)

        u0 = nominal_action.float()
        a = coefficients.float()
        b = lower_bounds.float()
        tolerance = self.tolerance
        best_action = None
        best_active: tuple[int, ...] = ()
        best_objective = float("inf")

        def consider(candidate: torch.Tensor, active: tuple[int, ...]) -> None:
            nonlocal best_action, best_active, best_objective
            residual = a @ candidate - b
            if bool((residual < -tolerance).any()):
                return
            objective = float(0.5 * (candidate - u0).square().sum().detach())
            if objective < best_objective:
                best_action = candidate
                best_active = active
                best_objective = objective

        if bool(((a @ u0) >= (b - tolerance)).all()):
            consider(u0, ())

        for active_count in range(1, min(action_dim, count) + 1):
            for active in combinations(range(count), active_count):
                indices = torch.tensor(active, device=a.device, dtype=torch.long)
                active_a = a.index_select(0, indices)
                active_b = b.index_select(0, indices)
                gram = active_a @ active_a.transpose(0, 1)
                rhs = active_b - active_a @ u0
                try:
                    multipliers = torch.linalg.lstsq(
                        gram, rhs.unsqueeze(-1)
                    ).solution.squeeze(-1)
                except RuntimeError:
                    continue
                if bool((multipliers < -tolerance).any()):
                    continue
                candidate = u0 + active_a.transpose(0, 1) @ multipliers
                consider(candidate, active)

        if best_action is None:
            violation = (b - a @ u0).clamp_min(0.0).max()
            return SafetyFilterResult(
                nominal_action.clone(),
                False,
                (),
                float(violation.detach()),
                float("inf"),
            )
        max_violation = (b - a @ best_action).clamp_min(0.0).max()
        return SafetyFilterResult(
            best_action.to(dtype=nominal_action.dtype),
            True,
            best_active,
            float(max_violation.detach()),
            best_objective,
        )

    def from_control_barrier(
        self,
        nominal_action: torch.Tensor,
        drift: torch.Tensor,
        control_matrix: torch.Tensor,
        barrier_value: torch.Tensor | float,
        barrier_gradient: torch.Tensor,
        alpha: float = 1.0,
    ) -> SafetyFilterResult:
        """Project a nominal control onto grad(h)(f+Gu)+alpha*h >= 0."""
        _finite_tensor("drift", drift)
        _finite_tensor("control_matrix", control_matrix)
        _finite_tensor("barrier_gradient", barrier_gradient)
        if drift.ndim != 1 or barrier_gradient.shape != drift.shape:
            raise ValueError("drift and barrier_gradient must have shape [state_dim].")
        if control_matrix.ndim != 2 or control_matrix.shape[0] != drift.numel():
            raise ValueError("control_matrix must have shape [state_dim, action_dim].")
        if not math.isfinite(float(alpha)) or alpha <= 0:
            raise ValueError("CBF alpha must be finite and positive.")
        h = torch.as_tensor(
            barrier_value, device=drift.device, dtype=drift.dtype
        )
        if h.numel() != 1 or not bool(torch.isfinite(h).all()):
            raise ValueError("barrier_value must be a finite scalar.")
        coefficients = (barrier_gradient @ control_matrix).reshape(1, -1)
        lower_bound = (-(barrier_gradient @ drift) - float(alpha) * h).reshape(1)
        return self.project(nominal_action, coefficients, lower_bound)


class ThreeFactorEligibilityTrace:
    """Local recurrent eligibility traces with a separate learning-signal factor.

    update() accumulates local pre/post terms; gradient() applies the third
    factor. This is an explicit e-prop-style factorization, not a claim that an
    arbitrary chosen learning signal equals the exact BPTT learning signal.
    """
    def __init__(self, decay: float = 0.95) -> None:
        if not math.isfinite(float(decay)) or not 0.0 <= decay < 1.0:
            raise ValueError("eligibility decay must be finite and in [0, 1).")
        self.decay = float(decay)

    def update(
        self,
        presynaptic: torch.Tensor,
        local_derivative: torch.Tensor,
        trace: Optional[torch.Tensor] = None,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _finite_tensor("presynaptic", presynaptic)
        _finite_tensor("local_derivative", local_derivative)
        if presynaptic.ndim != 2 or local_derivative.ndim != 2:
            raise ValueError("presynaptic and local_derivative must be [batch, features].")
        if presynaptic.shape[0] != local_derivative.shape[0]:
            raise ValueError("Eligibility batch dimensions must match.")
        expected = (
            presynaptic.shape[0],
            local_derivative.shape[1],
            presynaptic.shape[1],
        )
        if trace is None:
            trace = presynaptic.new_zeros(expected)
        else:
            _finite_tensor("trace", trace)
            if trace.shape != expected:
                raise ValueError(f"trace must have shape {expected}.")
        candidate = (
            self.decay * trace
            + local_derivative.unsqueeze(-1) * presynaptic.unsqueeze(-2)
        )
        if active is None:
            return candidate
        active = torch.as_tensor(active, device=presynaptic.device, dtype=torch.bool)
        if active.shape != (presynaptic.shape[0],):
            raise ValueError("active must have shape [batch].")
        return torch.where(active[:, None, None], candidate, trace)

    @staticmethod
    def gradient(
        trace: torch.Tensor,
        learning_signal: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        _finite_tensor("trace", trace)
        _finite_tensor("learning_signal", learning_signal)
        if trace.ndim != 3 or learning_signal.ndim != 2:
            raise ValueError("trace must be [batch, out, in] and learning_signal [batch, out].")
        if trace.shape[:2] != learning_signal.shape:
            raise ValueError("Eligibility and learning-signal dimensions do not match.")
        contribution = learning_signal.unsqueeze(-1) * trace
        if reduction == "mean":
            return contribution.mean(dim=0)
        if reduction == "sum":
            return contribution.sum(dim=0)
        raise ValueError("reduction must be 'mean' or 'sum'.")


class EventThresholdGate(nn.Module):
    """A deterministic sparse-event detector based on prediction-error norm."""
    def __init__(self, threshold: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(float(threshold)) or threshold < 0:
            raise ValueError("event threshold must be finite and non-negative.")
        self.threshold = float(threshold)

    def forward(self, prediction_error: torch.Tensor) -> dict[str, torch.Tensor]:
        _finite_tensor("prediction_error", prediction_error)
        if prediction_error.ndim < 2:
            raise ValueError("prediction_error must include a feature dimension.")
        magnitude = prediction_error.float().norm(dim=-1)
        active = magnitude >= self.threshold
        total = active.numel()
        event_count = active.sum()
        return {
            "active": active,
            "magnitude": magnitude,
            "event_count": event_count,
            "active_fraction": event_count.float() / max(1, total),
        }


__all__ = [
    "ControlBarrierSafetyFilter",
    "DiscreteActiveInferencePlanner",
    "EventThresholdGate",
    "ProjectedMetriplecticCell",
    "SafetyFilterResult",
    "ThreeFactorEligibilityTrace",
    "wasserstein2_diagonal_gaussian_squared",
]
