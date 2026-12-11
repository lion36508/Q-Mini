from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LIFEligibilityStep:
    spike: torch.Tensor
    voltage: torch.Tensor
    eligibility: torch.Tensor
    weight_delta: torch.Tensor


def lif_eprop_step(
    previous_voltage: torch.Tensor,
    previous_eligibility: torch.Tensor,
    presynaptic: torch.Tensor,
    weights: torch.Tensor,
    learning_signal: torch.Tensor,
    *,
    leak: float = 0.95,
    threshold: float = 1.0,
    surrogate_width: float = 0.5,
    surrogate_scale: float = 1.0,
    learning_rate: float = 1e-3,
) -> LIFEligibilityStep:
    """One local three-factor eligibility update for a single LIF neuron.

    The membrane update is v_pre = leak*v_prev + dot(w, pre); a hard spike
    resets v to zero. A triangular surrogate derivative supplies a local
    eligibility increment, and the weight update is -eta * learning_signal
    * eligibility. This is an e-prop-style approximation, not exact BPTT or a
    complete recurrent-network learning algorithm.
    """
    for name, tensor in (
        ("previous_voltage", previous_voltage),
        ("learning_signal", learning_signal),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1:
            raise TypeError(f"{name} must be a scalar tensor.")
    if (
        not isinstance(previous_eligibility, torch.Tensor)
        or previous_eligibility.ndim != 1
        or not isinstance(presynaptic, torch.Tensor)
        or presynaptic.ndim != 1
        or not isinstance(weights, torch.Tensor)
        or weights.ndim != 1
        or previous_eligibility.shape != presynaptic.shape
        or weights.shape != presynaptic.shape
    ):
        raise ValueError("Eligibility, presynaptic input and weights must be equal-length vectors.")
    reference = weights
    for name, tensor in (
        ("weights", weights),
        ("previous_voltage", previous_voltage),
        ("previous_eligibility", previous_eligibility),
        ("presynaptic", presynaptic),
        ("learning_signal", learning_signal),
    ):
        if (
            tensor.dtype != reference.dtype
            or tensor.device != reference.device
            or tensor.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"{name} must be finite and match weights float32/float64 dtype/device.")
    for name, value, allow_zero in (
        ("leak", leak, True),
        ("surrogate_width", surrogate_width, False),
        ("surrogate_scale", surrogate_scale, False),
        ("learning_rate", learning_rate, True),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        if value < 0 or (not allow_zero and value == 0):
            raise ValueError(f"{name} has an invalid sign or zero value.")
    if leak > 1:
        raise ValueError("leak must lie in [0, 1].")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError("threshold must be finite.")

    voltage_pre_reset = leak * previous_voltage.reshape(()) + torch.dot(weights, presynaptic)
    spike = (voltage_pre_reset >= threshold).to(dtype=weights.dtype)
    voltage = voltage_pre_reset * (1.0 - spike)
    surrogate = surrogate_scale * torch.clamp(
        1.0 - torch.abs(voltage_pre_reset - threshold) / surrogate_width,
        min=0.0,
    )
    eligibility = leak * (1.0 - spike) * previous_eligibility + surrogate * presynaptic
    weight_delta = -learning_rate * learning_signal.reshape(()) * eligibility
    return LIFEligibilityStep(spike, voltage, eligibility, weight_delta)
