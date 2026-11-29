from __future__ import annotations

import torch


def project_onto_affine_halfspace(
    nominal_action: torch.Tensor,
    normal: torch.Tensor,
    lower_bound: float | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Project onto normal @ action >= lower_bound with minimum L2 change.

    This is an exact reference filter for one affine inequality. It is not a
    general CLBF solver, does not handle multiple constraints, and does not
    prove forward invariance for a nonlinear system.
    """
    if (
        not isinstance(nominal_action, torch.Tensor)
        or nominal_action.ndim != 1
        or not nominal_action.is_floating_point()
    ):
        raise TypeError("nominal_action must be a rank-1 floating-point tensor.")
    if (
        not isinstance(normal, torch.Tensor)
        or normal.shape != nominal_action.shape
        or normal.device != nominal_action.device
        or normal.dtype != nominal_action.dtype
        or not torch.isfinite(normal).all()
        or not torch.isfinite(nominal_action).all()
    ):
        raise ValueError("normal must be finite and match nominal_action.")
    bound = torch.as_tensor(lower_bound, dtype=nominal_action.dtype, device=nominal_action.device)
    if bound.numel() != 1 or not torch.isfinite(bound):
        raise ValueError("lower_bound must be one finite scalar.")

    violation = bound - torch.dot(normal, nominal_action)
    if float(violation.detach().cpu()) <= 0.0:
        return nominal_action.clone()
    norm_sq = torch.dot(normal, normal)
    if float(norm_sq.detach().cpu()) <= eps:
        raise ValueError("The half-space is infeasible: zero normal with positive bound.")
    return nominal_action + (violation / norm_sq) * normal
