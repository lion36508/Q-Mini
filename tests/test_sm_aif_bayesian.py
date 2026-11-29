import pytest
import torch

from qmini.research.sm_aif import FiniteBayesianLens


def test_bayesian_lens_disintegration_recovers_joint_and_marginal():
    prior = torch.tensor([0.2, 0.8], dtype=torch.float64)
    forward = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
    lens = FiniteBayesianLens(prior, forward)
    inverse = lens.disintegration

    assert torch.allclose(lens.output_marginal, torch.tensor([0.34, 0.66], dtype=torch.float64))
    assert torch.all(inverse.defined)
    assert torch.allclose(inverse.reverse.sum(dim=1), torch.ones(2, dtype=torch.float64))
    assert torch.allclose(
        inverse.reverse * lens.output_marginal.unsqueeze(1),
        lens.joint.T,
    )
    assert torch.allclose(
        lens.update(0),
        torch.tensor([0.18 / 0.34, 0.16 / 0.34], dtype=torch.float64),
    )


def test_bayesian_lens_marks_zero_probability_reverse_as_undefined():
    prior = torch.tensor([1.0, 0.0], dtype=torch.float64)
    forward = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    lens = FiniteBayesianLens(prior, forward)
    inverse = lens.disintegration

    assert torch.equal(inverse.defined, torch.tensor([True, False]))
    assert torch.equal(inverse.reverse[1], torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="zero prior predictive"):
        lens.update(1)


def test_bayesian_lens_composition_matches_sequential_bayes_inverse():
    p_x = torch.tensor([0.3, 0.7], dtype=torch.float64)
    p_y_given_x = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    first = FiniteBayesianLens(p_x, p_y_given_x)

    p_y = first.output_marginal
    p_z_given_y = torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=torch.float64)
    second = FiniteBayesianLens(p_y, p_z_given_y)
    composed = first.compose(second)

    sequential_reverse = second.disintegration.reverse @ first.disintegration.reverse
    assert torch.allclose(composed.forward, p_y_given_x @ p_z_given_y)
    assert torch.allclose(composed.disintegration.reverse, sequential_reverse, atol=1e-12)


def test_bayesian_lens_rejects_incompatible_intermediate_prior():
    first = FiniteBayesianLens(
        torch.tensor([0.5, 0.5]),
        torch.tensor([[0.9, 0.1], [0.2, 0.8]]),
    )
    second = FiniteBayesianLens(
        torch.tensor([0.5, 0.5]),
        torch.tensor([[0.6, 0.4], [0.3, 0.7]]),
    )
    with pytest.raises(ValueError, match="next prior"):
        first.compose(second)


def test_bayesian_lens_rejects_malformed_probability_kernels():
    with pytest.raises(ValueError, match="sum to one"):
        FiniteBayesianLens(
            torch.tensor([0.5, 0.5]),
            torch.tensor([[0.5, 0.2], [0.1, 0.9]]),
        )
