from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MetriplecticOperators:
    """Finite-dimensional operators for the algebraic GENERIC structure.

    This container does not certify the Poisson Jacobi identity for a
    state-dependent tensor field.
    """

    poisson: torch.Tensor
    friction: torch.Tensor


def _validate_vector(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.numel() < 1:
        raise TypeError(f"{name} must be a non-empty rank-1 tensor.")
    if value.dtype not in (torch.float32, torch.float64) or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite and float32/float64.")


def _validate_scalar(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number.")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")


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
    """Construct projected operators satisfying algebraic GENERIC constraints.

    P_S projects orthogonally to grad(S), P_E to grad(E):
        L = P_S A P_S,       A^T = -A
        M = P_E G G^T P_E.

    Thus L^T=-L, L grad(S)=0, M^T=M>=0, and M grad(E)=0, to
    numerical precision. Both gradients must be non-degenerate. This
    parameterization is not a proof that a state-dependent L satisfies Jacobi.
    """
    _validate_vector("grad_energy", grad_energy)
    _validate_vector("grad_entropy", grad_entropy)
    if grad_energy.shape != grad_entropy.shape:
        raise ValueError("Energy and entropy gradients must have the same shape.")
    if grad_energy.device != grad_entropy.device or grad_energy.dtype != grad_entropy.dtype:
        raise ValueError("Energy and entropy gradients must share device and dtype.")
    _validate_scalar("eps", eps)
    _validate_scalar("symmetry_atol", symmetry_atol)
    _validate_scalar("symmetry_rtol", symmetry_rtol)

    n = grad_energy.numel()
    if not isinstance(skew_generator, torch.Tensor) or skew_generator.shape != (n, n):
        raise ValueError("skew_generator must have shape [state_dim, state_dim].")
    if skew_generator.dtype != grad_energy.dtype or skew_generator.device != grad_energy.device or not torch.isfinite(skew_generator).all():
        raise ValueError("skew_generator must be finite and share gradient dtype/device.")
    if not torch.allclose(skew_generator, -skew_generator.T, atol=symmetry_atol, rtol=symmetry_rtol):
        raise ValueError("skew_generator must be skew-symmetric.")
    if (
        not isinstance(friction_factor, torch.Tensor)
        or friction_factor.ndim != 2
        or friction_factor.shape[0] != n
    ):
        raise ValueError("friction_factor must have shape [state_dim, rank].")
    if friction_factor.dtype != grad_energy.dtype or friction_factor.device != grad_energy.device or not torch.isfinite(friction_factor).all():
        raise ValueError("friction_factor must be finite and share gradient dtype/device.")

    p_entropy = _orthogonal_projector(grad_entropy, eps=eps)
    p_energy = _orthogonal_projector(grad_energy, eps=eps)
    poisson = p_entropy @ skew_generator @ p_entropy
    raw_friction = p_energy @ friction_factor @ friction_factor.T @ p_energy
    friction = 0.5 * (raw_friction + raw_friction.T)
    return MetriplecticOperators(poisson, friction)


def _validate_operators(operators: MetriplecticOperators, reference: torch.Tensor) -> None:
    if not isinstance(operators, MetriplecticOperators):
        raise TypeError("operators must be a MetriplecticOperators instance.")
    n = reference.numel()
    for name, matrix in (("poisson", operators.poisson), ("friction", operators.friction)):
        if not isinstance(matrix, torch.Tensor) or matrix.shape != (n, n):
            raise ValueError(f"{name} operator must have shape [{n}, {n}].")
        if matrix.dtype != reference.dtype or matrix.device != reference.device or not torch.isfinite(matrix).all():
            raise ValueError(f"{name} operator must be finite and match gradient dtype/device.")


def metriplectic_vector_field(
    grad_energy: torch.Tensor,
    grad_entropy: torch.Tensor,
    operators: MetriplecticOperators,
) -> torch.Tensor:
    """Evaluate zdot = L grad(E) + M grad(S) after validating tensor contracts."""
    _validate_vector("grad_energy", grad_energy)
    _validate_vector("grad_entropy", grad_entropy)
    if grad_entropy.shape != grad_energy.shape:
        raise ValueError("Energy and entropy gradients must have equal shapes.")
    if grad_entropy.device != grad_energy.device or grad_entropy.dtype != grad_energy.dtype:
        raise ValueError("Energy and entropy gradients must share device and dtype.")
    _validate_operators(operators, grad_energy)
    return operators.poisson @ grad_energy + operators.friction @ grad_entropy


def metriplectic_invariant_report(
    grad_energy: torch.Tensor,
    grad_entropy: torch.Tensor,
    operators: MetriplecticOperators,
) -> dict[str, float | bool]:
    """Measure structural residuals; this numerical audit is not a proof."""
    _validate_vector("grad_energy", grad_energy)
    _validate_vector("grad_entropy", grad_entropy)
    if grad_entropy.shape != grad_energy.shape or grad_entropy.device != grad_energy.device or grad_entropy.dtype != grad_energy.dtype:
        raise ValueError("Energy and entropy gradients must share shape/device/dtype.")
    _validate_operators(operators, grad_energy)

    poisson, friction = operators.poisson, operators.friction
    dz = poisson @ grad_energy + friction @ grad_entropy
    min_eigenvalue = torch.linalg.eigvalsh(0.5 * (friction + friction.T)).min()
    values = {
        "poisson_skew_residual": torch.max(torch.abs(poisson + poisson.T)),
        "friction_symmetry_residual": torch.max(torch.abs(friction - friction.T)),
        "friction_min_eigenvalue": min_eigenvalue,
        "entropy_degeneracy_residual": torch.linalg.vector_norm(poisson @ grad_entropy),
        "energy_degeneracy_residual": torch.linalg.vector_norm(friction @ grad_energy),
        "energy_rate": torch.dot(grad_energy, dz),
        "entropy_rate": torch.dot(grad_entropy, dz),
    }
    report = {name: float(value.detach().cpu()) for name, value in values.items()}
    report["algebraic_constraints_pass"] = bool(
        report["poisson_skew_residual"] <= 1e-6
        and report["friction_symmetry_residual"] <= 1e-6
        and report["friction_min_eigenvalue"] >= -1e-6
        and report["entropy_degeneracy_residual"] <= 1e-6
        and report["energy_degeneracy_residual"] <= 1e-6
        and abs(report["energy_rate"]) <= 1e-6
        and report["entropy_rate"] >= -1e-6
    )
    return report
