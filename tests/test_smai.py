import torch
import pytest

from qmini.smai import (
    ControlBarrierSafetyFilter,
    DiscreteActiveInferencePlanner,
    EventThresholdGate,
    ProjectedMetriplecticCell,
    ThreeFactorEligibilityTrace,
    wasserstein2_diagonal_gaussian_squared,
)


def test_diagonal_gaussian_wasserstein2_matches_closed_form():
    mean_a = torch.tensor([[0.0, 0.0]])
    std_a = torch.tensor([[1.0, 2.0]])
    mean_b = torch.tensor([[3.0, 4.0]])
    std_b = torch.tensor([[2.0, 4.0]])
    distance_squared = wasserstein2_diagonal_gaussian_squared(
        mean_a, std_a, mean_b, std_b
    )
    # ||mu_a-mu_b||^2 + ||std_a-std_b||^2 = 25 + 5.
    assert torch.equal(distance_squared, torch.tensor([30.0]))


def test_diagonal_gaussian_wasserstein2_rejects_nonpositive_standard_deviation():
    with pytest.raises(ValueError, match="strictly positive"):
        wasserstein2_diagonal_gaussian_squared(
            torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 1.0]]),
            torch.zeros(1, 3), torch.ones(1, 3),
        )


def test_projected_metriplectic_cell_enforces_instantaneous_degeneracy_and_entropy_rate():
    torch.manual_seed(17)
    cell = ProjectedMetriplecticCell(d_model=16, rank=6, step_size=0.02)
    x = torch.randn(3, 5, 16, requires_grad=True)
    updated, diagnostics = cell(x, return_diagnostics=True)

    assert updated.shape == x.shape
    assert torch.isfinite(updated).all()
    assert torch.isfinite(diagnostics["energy"]).all()
    assert torch.isfinite(diagnostics["entropy"]).all()
    assert diagnostics["energy_rate"].abs().max() < 2e-5
    assert diagnostics["entropy_rate"].min() >= -2e-5
    assert diagnostics["L_grad_entropy_norm"].max() < 2e-5
    assert diagnostics["M_grad_energy_norm"].max() < 2e-5

    updated.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in cell.parameters()
    )


def test_projected_metriplectic_cell_handles_zero_state_without_nan():
    cell = ProjectedMetriplecticCell(d_model=8, rank=4)
    output, diagnostics = cell(
        torch.zeros(2, 3, 8), return_diagnostics=True
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(diagnostics["energy_rate"]).all()
    assert torch.isfinite(diagnostics["entropy_rate"]).all()


def test_discrete_active_inference_scores_information_seeking_policy():
    planner = DiscreteActiveInferencePlanner(epistemic_weight=1.0)
    belief = torch.tensor([[0.5, 0.5]])
    transition = torch.tensor([
        [[0.9, 0.1], [0.1, 0.9]],
        [[0.5, 0.5], [0.5, 0.5]],
    ])
    observation = torch.tensor([
        [[0.95, 0.05], [0.05, 0.95]],
        [[0.5, 0.5], [0.5, 0.5]],
    ])
    preferences = torch.tensor([0.5, 0.5])

    result = planner(belief, transition, observation, preferences)
    assert result["expected_free_energy"].shape == (1, 2)
    assert result["action"].shape == (1,)
    assert torch.isfinite(result["expected_free_energy"]).all()
    assert (result["information_gain"] >= 0).all()
    assert result["information_gain"][0, 0] > result["information_gain"][0, 1]
    assert int(result["action"][0]) == 0


def test_active_inference_planner_rejects_nonstochastic_transition_rows():
    planner = DiscreteActiveInferencePlanner()
    belief = torch.tensor([[1.0, 0.0]])
    transition = torch.ones(1, 2, 2)  # Rows sum to two, not one.
    observation = torch.full((1, 2, 2), 0.5)
    preferences = torch.tensor([0.5, 0.5])
    with pytest.raises(ValueError, match="transition row"):
        planner(belief, transition, observation, preferences)


def test_control_barrier_filter_projects_onto_minimum_distance_safe_action():
    safety = ControlBarrierSafetyFilter()
    result = safety.project(
        nominal_action=torch.tensor([0.0, 0.0]),
        coefficients=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        lower_bounds=torch.tensor([1.0, 2.0]),
    )
    assert result.feasible is True
    assert torch.allclose(result.action, torch.tensor([1.0, 2.0]), atol=1e-6)
    assert result.max_violation <= 1e-6


def test_control_barrier_filter_reports_infeasible_constraints_instead_of_claiming_safety():
    safety = ControlBarrierSafetyFilter()
    result = safety.project(
        nominal_action=torch.tensor([0.0]),
        coefficients=torch.tensor([[1.0], [-1.0]]),
        lower_bounds=torch.tensor([1.0, 1.0]),
    )
    assert result.feasible is False
    assert result.action.item() == 0.0
    assert result.max_violation > 0.0


def test_control_barrier_filter_converts_cbf_condition_to_control_halfspace():
    safety = ControlBarrierSafetyFilter()
    result = safety.from_control_barrier(
        nominal_action=torch.tensor([-2.0]),
        drift=torch.tensor([-1.0]),
        control_matrix=torch.tensor([[1.0]]),
        barrier_value=torch.tensor(0.5),
        barrier_gradient=torch.tensor([1.0]),
        alpha=2.0,
    )
    # -1 + u + 2*0.5 >= 0, hence the nearest safe control is u=0.
    assert result.feasible is True
    assert torch.allclose(result.action, torch.tensor([0.0]), atol=1e-6)


def test_three_factor_eligibility_trace_matches_hand_computation_and_holds_when_inactive():
    rule = ThreeFactorEligibilityTrace(decay=0.5)
    presynaptic = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    local_derivative = torch.tensor([[2.0], [1.0]])
    active = torch.tensor([True, False])
    previous = torch.ones(2, 1, 2)
    trace = rule.update(
        presynaptic, local_derivative, trace=previous, active=active
    )
    expected_active = 0.5 * previous[0] + local_derivative[0].unsqueeze(-1) * presynaptic[0].unsqueeze(0)
    assert torch.allclose(trace[0], expected_active)
    assert torch.equal(trace[1], previous[1])

    learning_signal = torch.tensor([[3.0], [0.0]])
    gradient = rule.gradient(trace, learning_signal)
    assert torch.allclose(gradient, (learning_signal.unsqueeze(-1) * trace).mean(0))


def test_event_threshold_gate_only_marks_prediction_errors_above_threshold():
    gate = EventThresholdGate(threshold=0.5)
    result = gate(torch.tensor([
        [[0.1, 0.1], [0.4, 0.0]],
        [[0.5, 0.0], [0.8, 0.8]],
    ]))
    assert result["active"].tolist() == [[False, False], [True, True]]
    assert int(result["event_count"]) == 2
    assert torch.isclose(result["active_fraction"], torch.tensor(0.5))
