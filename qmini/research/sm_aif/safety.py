from __future__ import annotations

import math

import torch


def _validate_action_system(
    nominal_action: torch.Tensor,
    constraint_matrix: torch.Tensor,
    lower_bounds: torch.Tensor,
) -> None:
    if (
        not isinstance(nominal_action, torch.Tensor)
        or nominal_action.ndim != 1
        or nominal_action.dtype not in (torch.float32, torch.float64)
        or nominal_action.numel() < 1
    ):
        raise TypeError("nominal_action must be a non-empty rank-1 float32/float64 tensor.")
    if not isinstance(constraint_matrix, torch.Tensor) or constraint_matrix.ndim != 2 or constraint_matrix.shape[1] != nominal_action.numel():
        raise ValueError("constraint_matrix must have shape [n_constraints, action_dim].")
    if not isinstance(lower_bounds, torch.Tensor) or lower_bounds.ndim != 1 or lower_bounds.numel() != constraint_matrix.shape[0]:
        raise ValueError("lower_bounds must have one value per constraint.")
    for name, tensor in (("constraint_matrix", constraint_matrix), ("lower_bounds", lower_bounds)):
        if tensor.dtype != nominal_action.dtype or tensor.device != nominal_action.device or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must be finite and match action dtype/device.")
    if not torch.isfinite(nominal_action).all():
        raise ValueError("nominal_action must be finite.")


def project_onto_affine_halfspace(
    nominal_action: torch.Tensor,
    normal: torch.Tensor,
    lower_bound: float | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact Euclidean projection onto normal @ action >= lower_bound."""
    if (
        not isinstance(nominal_action, torch.Tensor)
        or nominal_action.ndim != 1
        or nominal_action.numel() < 1
        or nominal_action.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError("nominal_action must be a non-empty rank-1 float32/float64 tensor.")
    if (
        not isinstance(normal, torch.Tensor)
        or normal.shape != nominal_action.shape
        or normal.device != nominal_action.device
        or normal.dtype != nominal_action.dtype
        or not torch.isfinite(normal).all()
        or not torch.isfinite(nominal_action).all()
    ):
        raise ValueError("normal must be finite and match nominal_action.")
    if isinstance(lower_bound, bool):
        raise TypeError("lower_bound must be a finite scalar.")
    bound = torch.as_tensor(lower_bound, dtype=nominal_action.dtype, device=nominal_action.device)
    if bound.numel() != 1 or not torch.isfinite(bound):
        raise ValueError("lower_bound must be one finite scalar.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative.")
    violation = bound - torch.dot(normal, nominal_action)
    if float(violation.detach().cpu()) <= 0.0:
        return nominal_action.clone()
    norm_sq = torch.dot(normal, normal)
    if float(norm_sq.detach().cpu()) <= eps:
        raise ValueError("The half-space is infeasible: zero normal with positive bound.")
    return nominal_action + (violation / norm_sq) * normal


def project_onto_polyhedron(
    nominal_action: torch.Tensor,
    constraint_matrix: torch.Tensor,
    lower_bounds: torch.Tensor,
    *,
    tolerance: float = 1e-7,
    max_iterations: int = 10_000,
) -> torch.Tensor:
    """Project onto {u: A u >= b} using Dykstra's cyclic half-space algorithm.

    This solves a convex Euclidean projection when the intersection is
    non-empty. It is not a nonlinear CLBF controller. Failure to converge
    raises RuntimeError rather than silently returning an unsafe action.
    """
    _validate_action_system(nominal_action, constraint_matrix, lower_bounds)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("tolerance must be a finite positive number.")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a finite positive number.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    matrix, bounds = constraint_matrix, lower_bounds
    n_constraints = matrix.shape[0]
    if n_constraints == 0:
        return nominal_action.clone()
    norms_sq = (matrix * matrix).sum(dim=1)
    zero_rows = norms_sq == 0
    if bool((zero_rows & (bounds > 0)).any().detach().cpu()):
        raise RuntimeError("The polyhedron is infeasible: a zero constraint normal has a positive bound.")
    active = ~zero_rows
    if not bool(active.any().detach().cpu()):
        return nominal_action.clone()

    x = nominal_action.clone()
    corrections = torch.zeros_like(matrix)
    for _ in range(max_iterations):
        previous = x.clone()
        for index in range(n_constraints):
            if not bool(active[index].detach().cpu()):
                continue
            normal = matrix[index]
            shifted = x + corrections[index]
            violation = bounds[index] - torch.dot(normal, shifted)
            projected = (
                shifted + (violation / norms_sq[index]) * normal
                if float(violation.detach().cpu()) > 0.0
                else shifted
            )
            corrections[index] = shifted - projected
            x = projected
        violations = bounds - matrix @ x
        max_violation = torch.clamp(violations, min=0).max()
        max_change = torch.linalg.vector_norm(x - previous, ord=float("inf"))
        if float(max_violation.detach().cpu()) <= tolerance and float(max_change.detach().cpu()) <= tolerance:
            return x
    raise RuntimeError(
        "Dykstra projection did not converge within max_iterations; "
        "the constraints may be infeasible or poorly conditioned."
    )
