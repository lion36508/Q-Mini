from __future__ import annotations

import math
from dataclasses import dataclass

import torch

_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _validate_probability_vector(name: str, value: torch.Tensor) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 1
        or value.numel() < 1
        or value.dtype not in _SUPPORTED_DTYPES
    ):
        raise ValueError(f"{name} must be a non-empty float32/float64 probability vector.")
    if not torch.isfinite(value).all() or bool((value < 0).any().detach().cpu()):
        raise ValueError(f"{name} must be finite and non-negative.")
    if not torch.isclose(value.sum(), value.new_tensor(1.0), atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} must sum to one.")


@dataclass(frozen=True)
class BayesianDisintegration:
    """A prior-dependent reverse channel defined almost everywhere.

    reverse[y, x] represents p(x|y). For observations with zero prior
    predictive probability, the reverse row is zero and defined[y] is False:
    a regular conditional distribution is only determined almost everywhere,
    so no posterior is claimed for an impossible event.
    """

    reverse: torch.Tensor
    defined: torch.Tensor


@dataclass(frozen=True)
class FiniteBayesianLens:
    """Finite categorical Bayesian lens from X to Y.

    forward[x, y] is p(y|x), prior[x] is p(x), and the reverse channel is
    derived from their joint distribution. Composition is allowed only when
    the second lens' prior equals the first lens' output marginal.

    This is a finite probability-kernel reference, not a general dependent
    Bayesian lens in an arbitrary Markov category.
    """

    prior: torch.Tensor
    forward: torch.Tensor

    def __post_init__(self) -> None:
        _validate_probability_vector("prior", self.prior)
        if (
            not isinstance(self.forward, torch.Tensor)
            or self.forward.ndim != 2
            or self.forward.shape[0] != self.prior.numel()
            or self.forward.shape[1] < 1
        ):
            raise ValueError("forward must have shape [num_input_states, num_output_states].")
        if (
            self.forward.dtype != self.prior.dtype
            or self.forward.device != self.prior.device
            or not torch.isfinite(self.forward).all()
            or bool((self.forward < 0).any().detach().cpu())
        ):
            raise ValueError("forward must be finite, non-negative and match prior dtype/device.")
        row_sums = self.forward.sum(dim=-1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6, rtol=1e-6):
            raise ValueError("Every forward channel row p(y|x) must sum to one.")

    @property
    def input_size(self) -> int:
        return int(self.prior.numel())

    @property
    def output_size(self) -> int:
        return int(self.forward.shape[1])

    @property
    def output_marginal(self) -> torch.Tensor:
        return self.prior @ self.forward

    @property
    def joint(self) -> torch.Tensor:
        return self.prior.unsqueeze(1) * self.forward

    @property
    def disintegration(self) -> BayesianDisintegration:
        """Return Bayes' reverse channel and a mask for zero-mass outputs."""
        marginal = self.output_marginal
        defined = marginal > 0
        safe_denominator = torch.where(defined, marginal, torch.ones_like(marginal))
        reverse = self.joint.T / safe_denominator.unsqueeze(1)
        reverse = torch.where(defined.unsqueeze(1), reverse, torch.zeros_like(reverse))
        return BayesianDisintegration(reverse=reverse, defined=defined)

    def update(self, observation: int) -> torch.Tensor:
        """Return p(x|y=observation), rejecting impossible output states."""
        if isinstance(observation, bool) or not isinstance(observation, int):
            raise TypeError("observation must be an integer output-state index.")
        if not 0 <= observation < self.output_size:
            raise ValueError("observation index is out of range.")
        inverse = self.disintegration
        if not bool(inverse.defined[observation].detach().cpu()):
            raise ValueError("Cannot condition on an observation with zero prior predictive probability.")
        return inverse.reverse[observation]

    def compose(
        self,
        next_lens: "FiniteBayesianLens",
        *,
        atol: float = 1e-6,
        rtol: float = 1e-6,
    ) -> "FiniteBayesianLens":
        """Compose X->Y and Y->Z after checking the intermediate prior.

        Equality between next_lens.prior and this lens' output marginal is
        essential: otherwise the reverse/update maps use inconsistent
        intermediate probability measures.
        """
        if not isinstance(next_lens, FiniteBayesianLens):
            raise TypeError("next_lens must be a FiniteBayesianLens.")
        for name, value in (("atol", atol), ("rtol", rtol)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite non-negative scalar.")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative scalar.")
        if (
            next_lens.prior.dtype != self.prior.dtype
            or next_lens.prior.device != self.prior.device
            or next_lens.input_size != self.output_size
        ):
            raise ValueError("The next lens' input space and prior tensor must match the current output.")
        if not torch.allclose(next_lens.prior, self.output_marginal, atol=atol, rtol=rtol):
            raise ValueError("Bayesian lens composition requires next prior == current output marginal.")
        return FiniteBayesianLens(
            prior=self.prior,
            forward=self.forward @ next_lens.forward,
        )
