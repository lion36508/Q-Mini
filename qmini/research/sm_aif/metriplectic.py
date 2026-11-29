from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MetriplecticOperators:
    """Finite-dimensional operators satisfying algebraic GENERIC constraints.

    This type does not establish the Poisson Jacobi identity for a
    state-dependent operator field.
    """

    poisson: torch.Tensor
    friction: torch.Tensor


def _validate_vector(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor) or value.ndim != 1:
        raise TypeError(f"{name} must be a rank-1 tensor.")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite and floating point.")


def _orthogonal_projector(normal: torch.Tensor, *, eps: float) -> torch.Tensor:
    norm_sq = torch.dot(normal, normal)
    if float(norm_sq.detach().cpu()) <= eps:
        raise ValueError("Projection normal is zero or numerically degenerate.")
    identity = torch.eye(normal.numel(), dtype=normal.dtype, device=normal.device)
    return identity - torch.outer(normal, normal) / norm_sq


def build_metriplectic_operators(
    grad_energy: torch.Tensor,
    grad_entropy: torch.Tensor,
    skew_generator: torch.Tensor,
    friction_factor: torch.Tensor,
    *,
    eps: float = 1e-12,
    symmetry_atol: float = 1e-7,
    symmetry_rtol: float = 1e-6,
) -> MetriplecticOperators:
    """Construct projected L and M satisfying the two GENERIC degeneracies.

    P_S projects orthogonally to grad_entropy and P_E to grad_energy:

        L = P_S A P_S,       A^T = -A
        M = P_E G G^T P_E.

    Therefore L is skew, L grad(S)=0, M is symmetric PSD, and
    M grad(E)=0, up to floating-point error. Both gradients must be nonzero.
    """
    _validate_vector("grad_energy", grad_energy)
    _validate_vector("grad_entropy", grad_entropy)
    if grad_energy.shape != grad_entropy.shape:
        raise ValueError("Energy and entropy gradients must have the same shape.")
    n = grad_energy.numel()
    if grad_energy.device != grad_entropy.device or grad_energy.dtype != grad_entropy.dtype:
        raise ValueError("Energy and entropy gradients must share device and dtype.")
    if not isinstance(skew_generator, torch.Tensor) or skew_generator.shape != (n, n):
        raise ValueError("skew_generator must have shape [state_dim, state_dim].")
    if skew_generator.device != grad_energy.device or skew_generator.dtype != grad_energy.dtype:
        raise ValueError("skew_generator must share gradient device and dtype.")
    if not torch.isfinite(skew_generator).all():
        raise ValueError("skew_generator must be finite.")
    if not torch.allclose(
        skew_generator, -skew_generator.transpose(-1, -2),
        atol=symmetry_atol, rtol=symmetry_rtol,
    ):
        raise ValueError("skew_generator must be skew-symmetric.")
    if (
        not isinstance(friction_factor, torch.Tensor)
        or friction_factor.ndim != 2 or friction_factor.shape[0] != n
    ):
        raise ValueError("friction_factor must have shape [state_dim, rank].")
    if friction_factor.device != grad_energy.device or friction_factor.dtype != grad_energy.dtype:
        raise ValueError("friction_factor must share gradient device and dtype.")
    if not torch.isfinite(friction_factor).all():
        raise ValueError("friction_factor must be finite.")

    p_entropy = _orthogonal_projector(grad_entropy, eps=eps)
    p_energy = _orthogonal_projector(grad_energy, eps=eps)
    poisson = p_entropy @ skew_generator @ p_entropy
    raw_friction = p_energy @ friction_factor @ friction_factor.transpose(-1, -2) @ p_energy
    friction = 0.5 * (raw_friction + raw_friction.transpose(-1, -2))
    return MetriplecticOperators(poisson=poisson, friction=friction)


def metriplectic_vector_field(
    grad_energy: torch.Tensor,
    grad_entropy: torch.Tensor,
    operators: MetriplecticOperators,
) -> torch.Tensor:
    """Evaluate zdot = L grad(E) + M grad(S) for supplied gradients."""
    _validate_vector("grad_energy", grad_energy)
    _validate_vector("grad_entropy", grad_entropy)
    n = grad_energy.numel()
    if grad_entropy.shape != grad_energy.shape:
        raise ValueError("Energy and entropy gradients must have equal shapes.")
    for name, matrix in (("poisson", operators.poisson), ("friction", operators.friction)):
        if matrix.shape != (n, n):
            raise ValueError(f"{name} operator has the wrong shape.")
        if matrix.device != grad_energy.device or matrix.dtype != grad_energy.dtype:
            raise ValueError(f"{name} operator has the wrong device or dtype.")
    return operators.poisson @ grad_energy + operators.friction @ grad_entropy
