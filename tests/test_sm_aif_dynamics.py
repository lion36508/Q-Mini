import math

import pytest
import torch

from qmini.research.sm_aif import lif_eprop_step, sample_tilted_compound_poisson


def test_eprop_local_eligibility_and_three_factor_update():
    output = lif_eprop_step(
        torch.tensor(0.2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([0.5, 0.25], dtype=torch.float64),
        torch.tensor([0.4, 0.8], dtype=torch.float64),
        torch.tensor(2.0, dtype=torch.float64),
        leak=0.5,
        threshold=1.0,
        surrogate_width=1.0,
        learning_rate=0.1,
    )
    assert float(output.spike) == 0.0
    expected_pre = 0.5 * 0.2 + 0.4 * 0.5 + 0.8 * 0.25
    expected_surrogate = 1.0 - abs(expected_pre - 1.0)
    assert torch.allclose(
        output.eligibility,
        expected_surrogate * torch.tensor([0.5, 0.25], dtype=torch.float64),
    )
    assert torch.allclose(output.weight_delta, -0.2 * output.eligibility)


def test_eprop_spike_resets_voltage_and_masks_previous_trace():
    output = lif_eprop_step(
        torch.tensor(0.9),
        torch.tensor([0.4]),
        torch.tensor([1.0]),
        torch.tensor([0.4]),
        torch.tensor(1.0),
        leak=0.9,
        threshold=1.0,
    )
    assert float(output.spike) == 1.0
    assert float(output.voltage) == 0.0
    assert torch.allclose(output.eligibility, torch.tensor([0.58]), atol=1e-6)


def test_eprop_rejects_invalid_leak():
    with pytest.raises(ValueError, match="leak"):
        lif_eprop_step(
            torch.tensor(0.0), torch.zeros(1), torch.ones(1), torch.ones(1),
            torch.tensor(1.0), leak=1.1,
        )


def test_compound_poisson_esscher_tilt_has_correct_intensity_and_mark_law():
    marks = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    probabilities = torch.tensor([0.5, 0.5], dtype=torch.float64)
    phi = torch.tensor([0.0, math.log(2.0)], dtype=torch.float64)
    result = sample_tilted_compound_poisson(
        initial_state=0.0,
        drift=0.0,
        diffusion_scale=0.0,
        time_horizon=0.0,
        base_intensity=4.0,
        mark_values=marks,
        base_mark_probabilities=probabilities,
        tilt_values=phi,
        generator=torch.Generator().manual_seed(22),
    )
    assert torch.allclose(result.tilted_intensity, torch.tensor(6.0, dtype=torch.float64))
    assert torch.allclose(
        result.tilted_mark_probabilities,
        torch.tensor([1.0 / 3.0, 2.0 / 3.0], dtype=torch.float64),
    )
    assert result.jump_marks.numel() == 0
    assert float(result.terminal_state) == 0.0


def test_compound_poisson_sample_is_reproducible_and_chronological():
    args = dict(
        initial_state=1.0,
        drift=0.25,
        diffusion_scale=0.0,
        time_horizon=3.0,
        base_intensity=2.0,
        mark_values=torch.tensor([-1.0, 1.0]),
        base_mark_probabilities=torch.tensor([0.5, 0.5]),
        tilt_values=torch.tensor([0.0, 0.0]),
    )
    first = sample_tilted_compound_poisson(
        **args, generator=torch.Generator().manual_seed(5)
    )
    second = sample_tilted_compound_poisson(
        **args, generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(first.event_times, second.event_times)
    assert torch.equal(first.jump_marks, second.jump_marks)
    assert torch.all(first.event_times[1:] >= first.event_times[:-1])
    expected = 1.0 + 0.25 * 3.0 + first.jump_marks.sum()
    assert torch.allclose(first.terminal_state, expected)


def test_compound_poisson_rejects_invalid_mark_mass():
    with pytest.raises(ValueError, match="sum to one"):
        sample_tilted_compound_poisson(
            0.0, 0.0, 0.0, 1.0, 1.0,
            torch.tensor([1.0, 2.0]),
            torch.tensor([0.2, 0.2]),
            torch.zeros(2),
        )



def test_compound_poisson_sampler_has_explicit_event_allocation_cap():
    with pytest.raises(ValueError, match="max_events"):
        sample_tilted_compound_poisson(
            initial_state=0.0,
            drift=0.0,
            diffusion_scale=0.0,
            time_horizon=10.0,
            base_intensity=10.0,
            mark_values=torch.tensor([-1.0, 1.0]),
            base_mark_probabilities=torch.tensor([0.5, 0.5]),
            tilt_values=torch.zeros(2),
            max_events=5,
            generator=torch.Generator().manual_seed(1),
        )
