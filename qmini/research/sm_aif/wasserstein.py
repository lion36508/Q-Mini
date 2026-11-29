from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SinkhornResult:
    transport_cost_estimate: torch.Tensor
    regularized_objective: torch.Tensor
    coupling: torch.Tensor
    marginal_error: torch.Tensor
    iterations: int
    converged: bool


def _validate_mass(name: str, mass: torch.Tensor, expected_size: int) -> torch.Tensor:
    if (
        not isinstance(mass, torch.Tensor)
        or mass.ndim != 1
        or mass.numel() != expected_size
        or not mass.is_floating_point()
    ):
        raise ValueError(f"{name} must be a rank-1 probability vector of length {expected_size}.")
    if not torch.isfinite(mass).all() or bool((mass < 0).any().detach().cpu()):
        raise ValueError(f"{name} must be finite and non-negative.")
    total = mass.sum()
    if not torch.isclose(total, total.new_tensor(1.0), atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} must sum to one.")
    return mass / total


def sinkhorn_transport(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    source_mass: torch.Tensor,
    target_mass: torch.Tensor,
    *,
    regularization: float = 0.05,
    tolerance: float = 1e-7,
    max_iterations: int = 2_000,
) -> SinkhornResult:
    """Compute an entropically regularized discrete transport coupling.

    The squared-Euclidean cost of the returned coupling approximates W2^2,
    but is not the exact unregularized Wasserstein distance. The regularized
    objective is reported separately so the entropy penalty is not hidden.
    """
    if (
        not isinstance(source_points, torch.Tensor)
        or not isinstance(target_points, torch.Tensor)
        or source_points.ndim != 2
        or target_points.ndim != 2
        or source_points.shape[1] < 1
        or source_points.shape[1] != target_points.shape[1]
        or source_points.shape[0] < 1
        or target_points.shape[0] < 1
    ):
        raise ValueError("Point clouds must have shapes [n, d] and [m, d] with d > 0.")
    if (
        source_points.dtype not in (torch.float32, torch.float64)
        or target_points.dtype != source_points.dtype
        or source_points.device != target_points.device
    ):
        raise ValueError("Point clouds must share float32/float64 dtype and device.")
    if not torch.isfinite(source_points).all() or not torch.isfinite(target_points).all():
        raise ValueError("Point clouds must be finite.")
    for name, value in (("regularization", regularization), ("tolerance", tolerance)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    a = _validate_mass("source_mass", source_mass, source_points.shape[0])
    b = _validate_mass("target_mass", target_mass, target_points.shape[0])
    if (
        a.device != source_points.device or b.device != source_points.device
        or a.dtype != source_points.dtype or b.dtype != source_points.dtype
    ):
        raise ValueError("Mass vectors must share point-cloud dtype and device.")

    cost = torch.cdist(source_points, target_points, p=2).square()
    if not torch.isfinite(cost).all():
        raise ValueError("Squared pairwise transport costs overflowed; rescale the point clouds.")
    log_kernel = -cost / regularization
    if not torch.isfinite(log_kernel).all():
        raise ValueError(
            "Cost/regularization exceeds the dtype's dynamic range; use float64, "
            "rescale point clouds, or increase regularization."
        )
    log_a = torch.where(a > 0, a.log(), torch.full_like(a, -torch.inf))
    log_b = torch.where(b > 0, b.log(), torch.full_like(b, -torch.inf))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    coupling = torch.zeros_like(cost)
    marginal_error = cost.new_tensor(float("inf"))
    converged = False

    for iteration in range(1, max_iterations + 1):
        log_u = log_a - torch.logsumexp(log_kernel + log_v.unsqueeze(0), dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u.unsqueeze(1), dim=0)
        if iteration == 1 or iteration % 10 == 0 or iteration == max_iterations:
            coupling = torch.exp(log_u.unsqueeze(1) + log_kernel + log_v.unsqueeze(0))
            row_error = torch.max(torch.abs(coupling.sum(dim=1) - a))
            column_error = torch.max(torch.abs(coupling.sum(dim=0) - b))
            marginal_error = torch.maximum(row_error, column_error)
            if float(marginal_error.detach().cpu()) <= tolerance:
                converged = True
                break

    safe_plan = torch.where(coupling > 0, coupling, torch.ones_like(coupling))
    entropy_term = torch.where(
        coupling > 0,
        coupling * (safe_plan.log() - 1.0),
        torch.zeros_like(coupling),
    )
    transport_cost = (coupling * cost).sum()
    regularized_objective = transport_cost + regularization * entropy_term.sum()
    return SinkhornResult(
        transport_cost_estimate=transport_cost,
        regularized_objective=regularized_objective,
        coupling=coupling,
        marginal_error=marginal_error,
        iterations=iteration,
        converged=converged,
    )


def sinkhorn_divergence(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    source_mass: torch.Tensor,
    target_mass: torch.Tensor,
    *,
    regularization: float = 0.05,
    tolerance: float = 1e-7,
    max_iterations: int = 2_000,
) -> torch.Tensor:
    """Return a debiased entropic Sinkhorn divergence estimate, not exact W2^2."""
    cross = sinkhorn_transport(
        source_points, target_points, source_mass, target_mass,
        regularization=regularization, tolerance=tolerance, max_iterations=max_iterations,
    )
    source_self = sinkhorn_transport(
        source_points, source_points, source_mass, source_mass,
        regularization=regularization, tolerance=tolerance, max_iterations=max_iterations,
    )
    target_self = sinkhorn_transport(
        target_points, target_points, target_mass, target_mass,
        regularization=regularization, tolerance=tolerance, max_iterations=max_iterations,
    )
    if not (cross.converged and source_self.converged and target_self.converged):
        raise RuntimeError("Sinkhorn divergence did not converge for all three transport problems.")
    return cross.regularized_objective - 0.5 * (
        source_self.regularized_objective + target_self.regularized_objective
    )
