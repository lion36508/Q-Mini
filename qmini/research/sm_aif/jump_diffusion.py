from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CompoundPoissonJumpSample:
    terminal_state: torch.Tensor
    event_times: torch.Tensor
    jump_marks: torch.Tensor
    tilted_intensity: torch.Tensor
    tilted_mark_probabilities: torch.Tensor


def sample_tilted_compound_poisson(
    initial_state: float,
    drift: float,
    diffusion_scale: float,
    time_horizon: float,
    base_intensity: float,
    mark_values: torch.Tensor,
    base_mark_probabilities: torch.Tensor,
    tilt_values: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    max_events: int = 1_000_000,
) -> CompoundPoissonJumpSample:
    """Sample a finite-activity Esscher-tilted compound-Poisson jump diffusion.

    A discrete base Lévy measure nu has intensity lambda and mark probabilities
    p_k. The tilted measure is nu_phi(k)=lambda*p_k*exp(phi_k), hence its
    total intensity is lambda_phi=lambda*sum_k p_k*exp(phi_k), and its
    normalized mark probabilities are proportional to p_k*exp(phi_k).

    The terminal state adds drift, a Gaussian Brownian increment and sampled
    jumps. This is exact for finite discrete compound-Poisson activity; it is
    NOT a simulator for arbitrary/infinite-activity Lévy processes.
    """
    scalar_values = {
        "initial_state": initial_state,
        "drift": drift,
        "diffusion_scale": diffusion_scale,
        "time_horizon": time_horizon,
        "base_intensity": base_intensity,
    }
    for name, value in scalar_values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite scalar.")
    if diffusion_scale < 0 or time_horizon < 0 or base_intensity < 0:
        raise ValueError("diffusion_scale, time_horizon and base_intensity must be non-negative.")
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
        raise ValueError("max_events must be a positive integer.")

    if (
        not isinstance(mark_values, torch.Tensor)
        or mark_values.ndim != 1
        or mark_values.numel() < 1
        or mark_values.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("mark_values must be a non-empty float32/float64 vector.")
    for name, tensor in (
        ("base_mark_probabilities", base_mark_probabilities),
        ("tilt_values", tilt_values),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != mark_values.shape
            or tensor.dtype != mark_values.dtype
            or tensor.device != mark_values.device
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"{name} must be finite and match mark_values shape/dtype/device.")
    if not torch.isfinite(mark_values).all():
        raise ValueError("mark_values must be finite.")
    if bool((base_mark_probabilities < 0).any().detach().cpu()):
        raise ValueError("Base mark probabilities must be non-negative.")
    total_probability = base_mark_probabilities.sum()
    if not torch.isclose(total_probability, total_probability.new_tensor(1.0), atol=1e-6, rtol=1e-6):
        raise ValueError("Base mark probabilities must sum to one.")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("generator must be a torch.Generator or None.")
        if torch.device(generator.device) != mark_values.device:
            raise ValueError("generator and mark_values must share a device.")

    positive = base_mark_probabilities > 0
    log_weights = torch.where(
        positive,
        base_mark_probabilities.log() + tilt_values,
        torch.full_like(base_mark_probabilities, -torch.inf),
    )
    log_partition = torch.logsumexp(log_weights, dim=0)
    if not torch.isfinite(log_partition):
        raise ValueError("Tilted mark measure has no finite positive mass.")
    tilted_probabilities = torch.softmax(log_weights, dim=0)
    tilted_intensity = mark_values.new_tensor(base_intensity) * torch.exp(log_partition)
    expected_count = tilted_intensity * time_horizon
    if not torch.isfinite(tilted_intensity) or not torch.isfinite(expected_count):
        raise ValueError("Tilted event rate overflowed; reduce the tilt or base intensity.")
    if float(expected_count.detach().cpu()) > max_events:
        raise ValueError(
            f"Expected event count exceeds max_events={max_events}; "
            "reduce the time horizon/intensity/tilt or raise the explicit cap."
        )

    count_tensor = torch.poisson(expected_count, generator=generator)
    count = int(count_tensor.detach().cpu())
    # Bound the realized Poisson sample as well as its expectation: a random
    # upper-tail draw can exceed the mean-based allocation estimate.
    if count > max_events:
        raise ValueError(
            f"Realized event count {count} exceeds max_events={max_events}; "
            "increase the explicit cap or reduce the event rate."
        )
    if count:
        event_times = torch.sort(
            torch.rand(count, dtype=mark_values.dtype, device=mark_values.device, generator=generator)
            * time_horizon
        ).values
        indices = torch.multinomial(
            tilted_probabilities, count, replacement=True, generator=generator
        )
        marks = mark_values.index_select(0, indices)
    else:
        event_times = mark_values.new_empty((0,))
        marks = mark_values.new_empty((0,))

    brownian = torch.randn((), dtype=mark_values.dtype, device=mark_values.device, generator=generator)
    initial = mark_values.new_tensor(initial_state)
    terminal = (
        initial
        + mark_values.new_tensor(drift * time_horizon)
        + mark_values.new_tensor(diffusion_scale * math.sqrt(time_horizon)) * brownian
        + marks.sum()
    )
    if not torch.isfinite(terminal):
        raise ValueError("The sampled terminal state overflowed the supported dtype.")
    return CompoundPoissonJumpSample(
        terminal_state=terminal,
        event_times=event_times,
        jump_marks=marks,
        tilted_intensity=tilted_intensity,
        tilted_mark_probabilities=tilted_probabilities,
    )
