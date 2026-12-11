from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VariationalFreeEnergy:
    value: torch.Tensor
    kl_to_posterior: torch.Tensor
    negative_log_evidence: torch.Tensor
    posterior: torch.Tensor


@dataclass(frozen=True)
class ExpectedFreeEnergy:
    value: torch.Tensor
    risk: torch.Tensor
    ambiguity: torch.Tensor
    epistemic_value: torch.Tensor
    predictive_observations: torch.Tensor


def _require_probability_vector(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.numel() < 1:
        raise TypeError(f"{name} must be a non-empty rank-1 tensor.")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite and floating point.")
    if bool((value < 0).any().detach().cpu()):
        raise ValueError(f"{name} must be non-negative.")
    total = value.sum()
    if not torch.isclose(total, total.new_tensor(1.0), atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} must sum to one.")
    return value / total


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    safe_log = torch.where(
        probabilities > 0,
        torch.log(probabilities),
        torch.zeros_like(probabilities),
    )
    return -(probabilities * safe_log).sum()


def categorical_variational_free_energy(
    log_q: torch.Tensor,
    log_joint: torch.Tensor,
    *,
    normalization_atol: float = 1e-6,
) -> VariationalFreeEnergy:
    """Compute F[q] = E_q[log q(s) - log p(o,s)] for finite states.

    log_q must be normalized over its state dimension. log_joint may be
    unnormalized but must assign positive evidence mass. Zero-q states may
    contain -inf without creating 0 * -inf NaNs.
    """
    if (
        not isinstance(log_q, torch.Tensor)
        or not isinstance(log_joint, torch.Tensor)
        or log_q.ndim != 1
        or log_q.numel() < 1
        or log_joint.shape != log_q.shape
    ):
        raise TypeError("log_q and log_joint must be equal-length non-empty rank-1 tensors.")
    if (
        not log_q.is_floating_point()
        or not log_joint.is_floating_point()
        or log_q.device != log_joint.device
        or log_q.dtype != log_joint.dtype
    ):
        raise ValueError("log_q and log_joint must share floating dtype and device.")
    if torch.isnan(log_q).any() or torch.isposinf(log_q).any():
        raise ValueError("log_q may contain finite values or -inf, but not NaN/+inf.")
    if torch.isnan(log_joint).any() or torch.isposinf(log_joint).any():
        raise ValueError("log_joint may contain finite values or -inf, but not NaN/+inf.")
    if (
        isinstance(normalization_atol, bool)
        or not isinstance(normalization_atol, (int, float))
        or not math.isfinite(normalization_atol)
        or normalization_atol <= 0
    ):
        raise ValueError("normalization_atol must be finite and positive.")
    log_q_norm = torch.logsumexp(log_q, dim=0)
    if not torch.isfinite(log_q_norm) or not torch.isclose(
        log_q_norm, log_q_norm.new_zeros(()), atol=normalization_atol, rtol=0
    ):
        raise ValueError("log_q must be normalized (logsumexp(log_q) == 0).")
    log_evidence = torch.logsumexp(log_joint, dim=0)
    if not torch.isfinite(log_evidence):
        raise ValueError("log_joint must contain at least one state with positive mass.")

    q = torch.exp(log_q)
    safe_log_q = torch.where(q > 0, log_q, torch.zeros_like(log_q))
    safe_log_joint = torch.where(q > 0, log_joint, torch.zeros_like(log_joint))
    value = (q * (safe_log_q - safe_log_joint)).sum()
    posterior = torch.exp(log_joint - log_evidence)
    kl = value + log_evidence
    return VariationalFreeEnergy(
        value=value,
        kl_to_posterior=kl,
        negative_log_evidence=-log_evidence,
        posterior=posterior,
    )


def expected_free_energy_categorical(
    q_states: torch.Tensor,
    likelihood_observations_given_states: torch.Tensor,
    preferred_observations: torch.Tensor,
) -> ExpectedFreeEnergy:
    """Compute one explicit discrete risk+ambiguity EFE decomposition.

    q_states has shape [S], likelihood has shape [S,O], and preferences
    have shape [O]. The reported terms are:
      risk = KL(q(o) || p_pref(o))
      ambiguity = E_q(s)[H(p(o|s))]
      epistemic_value = I_q(S;O) = H(q(o)) - ambiguity.
    EFE is defined here as risk + ambiguity. If q(o)>0 where p_pref(o)=0,
    risk is +inf, which correctly represents an impossible preferred outcome.
    This is one finite categorical convention, not every Active-Inference EFE.
    """
    q_s = _require_probability_vector("q_states", q_states)
    preferences = _require_probability_vector("preferred_observations", preferred_observations)
    if (
        not isinstance(likelihood_observations_given_states, torch.Tensor)
        or likelihood_observations_given_states.ndim != 2
        or likelihood_observations_given_states.shape != (q_s.numel(), preferences.numel())
    ):
        raise ValueError("likelihood_observations_given_states must have shape [S, O].")
    likelihood = likelihood_observations_given_states
    if (
        not likelihood.is_floating_point()
        or likelihood.device != q_s.device
        or likelihood.dtype != q_s.dtype
        or preferences.device != q_s.device
        or preferences.dtype != q_s.dtype
    ):
        raise ValueError("All distributions must share floating dtype and device.")
    if not torch.isfinite(likelihood).all() or bool((likelihood < 0).any().detach().cpu()):
        raise ValueError("Likelihood probabilities must be finite and non-negative.")
    row_sums = likelihood.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6, rtol=1e-6):
        raise ValueError("Every likelihood row p(o|s) must sum to one.")

    predictive = q_s @ likelihood
    safe_log_predictive = torch.where(predictive > 0, predictive.log(), torch.zeros_like(predictive))
    safe_log_preferences = torch.where(
        predictive > 0,
        preferences.log(),
        torch.zeros_like(preferences),
    )
    risk = (predictive * (safe_log_predictive - safe_log_preferences)).sum()
    ambiguity = sum(
        q_s[index] * _entropy(likelihood[index])
        for index in range(q_s.numel())
    )
    epistemic = _entropy(predictive) - ambiguity
    return ExpectedFreeEnergy(
        value=risk + ambiguity,
        risk=risk,
        ambiguity=ambiguity,
        epistemic_value=epistemic,
        predictive_observations=predictive,
    )
