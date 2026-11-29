import torch
import pytest

from qmini.smai import (
    CellularSheafComplex,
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


def test_cellular_sheaf_coboundary_and_zero_laplacian_global_sections():
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    sheaf = CellularSheafComplex(
        n_vertices=3,
        edge_index=edge_index,
        vertex_dim=1,
        edge_dim=1,
    )
    with torch.no_grad():
        sheaf.tail_restriction.fill_(1.0)
        sheaf.head_restriction.fill_(1.0)

    constant_section = torch.ones(2, 3, 1)
    compatible = sheaf(constant_section, return_laplacian=True)
    assert torch.equal(compatible["coboundary"], torch.zeros(2, 2, 1))
    assert torch.equal(compatible["energy"], torch.zeros(2))
    laplacian = compatible["laplacian_0"]
    assert torch.allclose(laplacian, laplacian.T, atol=1e-7)
    assert torch.linalg.eigvalsh(laplacian).min() >= -1e-6
    assert torch.allclose(
        laplacian @ constant_section[0].reshape(-1),
        torch.zeros(3),
        atol=1e-7,
    )

    inconsistent_section = torch.tensor([[[1.0], [2.0], [4.0]]])
    inconsistent = sheaf(inconsistent_section)
    assert inconsistent["energy"].item() > 0.0
    assert not bool(inconsistent["consistent"].item())


def test_cellular_sheaf_persistent_h0_profile_tracks_edge_filtration():
    sheaf = CellularSheafComplex(
        n_vertices=3,
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        vertex_dim=1,
        edge_dim=1,
        edge_filtration=torch.tensor([0.5, 1.0]),
    )
    profile = sheaf.persistent_h0_profile(torch.tensor([0.25, 0.5, 1.0]))
    assert [item["active_edges"] for item in profile] == [0, 1, 2]
    assert [item["h0_dimension_estimate"] for item in profile] == [3, 2, 1]


def test_cellular_sheaf_restriction_maps_receive_gradient():
    sheaf = CellularSheafComplex(
        n_vertices=3,
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        vertex_dim=2,
        edge_dim=2,
    )
    sections = torch.randn(4, 3, 2, requires_grad=True)
    loss = sheaf(sections)["energy"].mean()
    loss.backward()
    assert sections.grad is not None and torch.isfinite(sections.grad).all()
    assert sheaf.tail_restriction.grad is not None
    assert sheaf.head_restriction.grad is not None
    assert torch.isfinite(sheaf.tail_restriction.grad).all()
    assert torch.isfinite(sheaf.head_restriction.grad).all()


def test_cellular_sheaf_empty_edge_complex_has_full_h0_kernel():
    sheaf = CellularSheafComplex(
        n_vertices=4,
        edge_index=torch.empty(2, 0, dtype=torch.long),
        vertex_dim=3,
    )
    sections = torch.randn(2, 4, 3)
    result = sheaf(sections, return_laplacian=True)
    assert result["coboundary"].shape == (2, 0, 3)
    assert result["energy"].tolist() == [0.0, 0.0]
    assert result["laplacian_0"].shape == (12, 12)
    profile = sheaf.persistent_h0_profile(torch.tensor([0.0, 1.0]))
    assert [item["h0_dimension_estimate"] for item in profile] == [12, 12]
