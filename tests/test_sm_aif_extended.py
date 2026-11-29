import math

import pytest
import torch

from qmini.research.sm_aif import (
    FiniteBayesianLens,
    FiniteCausalModel,
    bind,
    build_graph_sheaf_coboundary,
    build_metriplectic_operators,
    bundle,
    categorical_variational_free_energy,
    cosine_similarity,
    expected_free_energy_categorical,
    hodge_laplacian,
    metriplectic_invariant_report,
    metriplectic_vector_field,
    permute,
    project_onto_affine_halfspace,
    project_onto_polyhedron,
    random_bipolar_hypervectors,
    section_consistency_residual,
    sinkhorn_divergence,
    sinkhorn_transport,
)


def test_weighted_hodge_is_self_adjoint_in_cochain_metric_and_psd():
    delta_previous = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    metric_previous = torch.tensor([[2.0]], dtype=torch.float64)
    metric_current = torch.diag(torch.tensor([2.0, 3.0], dtype=torch.float64))
    laplacian = hodge_laplacian(
        delta_previous, None,
        metric_previous=metric_previous,
        metric_current=metric_current,
    )
    weighted = metric_current @ laplacian
    assert torch.allclose(weighted, weighted.T, atol=1e-12)
    assert torch.linalg.eigvalsh(weighted).min() >= -1e-12


def test_weighted_hodge_rejects_non_positive_definite_inner_product():
    delta = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    bad_metric = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="positive definite"):
        hodge_laplacian(None, delta, metric_current=bad_metric)


def test_hodge_rejects_negative_or_nonfinite_chain_tolerance():
    delta = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="finite non-negative"):
        hodge_laplacian(None, delta, chain_atol=-1.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        hodge_laplacian(None, delta, metric_rtol=float("nan"))


def test_graph_sheaf_no_edges_has_empty_coboundary():
    delta = build_graph_sheaf_coboundary(2, [], [1, 2], [], [], [])
    assert delta.shape == (0, 3)


def test_section_residual_rejects_nan_values():
    with pytest.raises(ValueError, match="finite"):
        section_consistency_residual(
            torch.tensor([[1.0, -1.0]]),
            torch.tensor([float("nan"), 0.0]),
        )


def test_metriplectic_invariant_report_checks_all_generic_constraints():
    torch.manual_seed(91)
    dtype = torch.float64
    grad_energy = torch.tensor([1.0, -0.5, 2.0], dtype=dtype)
    grad_entropy = torch.tensor([0.2, 1.3, -0.7], dtype=dtype)
    raw = torch.randn(3, 3, dtype=dtype)
    operators = build_metriplectic_operators(
        grad_energy, grad_entropy, raw - raw.T,
        torch.randn(3, 2, dtype=dtype),
    )
    report = metriplectic_invariant_report(grad_energy, grad_entropy, operators)
    assert report["algebraic_constraints_pass"] is True
    assert abs(report["energy_rate"]) < 1e-10
    assert report["entropy_rate"] >= -1e-10


def test_metriplectic_rejects_degenerate_gradients_and_bad_tolerances():
    grad = torch.tensor([1.0, 2.0], dtype=torch.float64)
    skew = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    factor = torch.ones(2, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="degenerate"):
        build_metriplectic_operators(grad, torch.zeros_like(grad), skew, factor)
    with pytest.raises(ValueError, match="finite non-negative"):
        build_metriplectic_operators(grad, grad.flip(0), skew, factor, eps=float("nan"))


def test_metriplectic_vector_field_rejects_forged_operator_shape():
    from qmini.research.sm_aif import MetriplecticOperators

    grad = torch.tensor([1.0, 2.0])
    forged = MetriplecticOperators(torch.zeros(1, 1), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="poisson"):
        metriplectic_vector_field(grad, grad.flip(0), forged)


def test_polyhedron_projection_satisfies_multiple_constraints():
    nominal = torch.tensor([0.0, 0.0], dtype=torch.float64)
    matrix = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], dtype=torch.float64)
    bounds = torch.tensor([1.0, 2.0, -4.0], dtype=torch.float64)
    projected = project_onto_polyhedron(nominal, matrix, bounds)
    assert torch.all(matrix @ projected >= bounds - 1e-7)
    assert torch.allclose(projected, torch.tensor([1.0, 2.0], dtype=torch.float64), atol=1e-6)


def test_polyhedron_projection_rejects_infeasible_intersection():
    nominal = torch.tensor([0.0], dtype=torch.float64)
    matrix = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    bounds = torch.tensor([1.0, 0.0], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="did not converge"):
        project_onto_polyhedron(nominal, matrix, bounds, max_iterations=200, tolerance=1e-10)


def test_polyhedron_projection_detects_impossible_zero_normal():
    with pytest.raises(RuntimeError, match="zero constraint normal"):
        project_onto_polyhedron(
            torch.zeros(2), torch.tensor([[0.0, 0.0]]), torch.tensor([0.25])
        )


def test_single_halfspace_projection_remains_exact():
    nominal = torch.tensor([0.0, 2.0], dtype=torch.float64)
    normal = torch.tensor([1.0, 0.0], dtype=torch.float64)
    safe = project_onto_affine_halfspace(nominal, normal, 1.0)
    assert torch.allclose(safe, torch.tensor([1.0, 2.0], dtype=torch.float64))


def test_variational_free_energy_matches_posterior_identity():
    log_joint = torch.log(torch.tensor([0.2, 0.3], dtype=torch.float64))
    posterior = torch.tensor([0.4, 0.6], dtype=torch.float64)
    result = categorical_variational_free_energy(posterior.log(), log_joint)
    assert torch.allclose(result.value, torch.tensor(-math.log(0.5), dtype=torch.float64))
    assert abs(float(result.kl_to_posterior)) < 1e-12
    assert torch.allclose(result.posterior, posterior)


def test_variational_free_energy_handles_zero_q_without_nan():
    log_q = torch.tensor([-torch.inf, 0.0], dtype=torch.float64)
    log_joint = torch.tensor([-torch.inf, math.log(0.4)], dtype=torch.float64)
    result = categorical_variational_free_energy(log_q, log_joint)
    assert torch.isfinite(result.value)
    assert not torch.isnan(result.value)
    assert torch.equal(result.posterior, torch.tensor([0.0, 1.0], dtype=torch.float64))


def test_variational_free_energy_is_infinite_for_q_mass_on_impossible_state():
    log_q = torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64))
    log_joint = torch.tensor([-torch.inf, math.log(0.5)], dtype=torch.float64)
    result = categorical_variational_free_energy(log_q, log_joint)
    assert torch.isinf(result.value) and result.value > 0


def test_variational_free_energy_rejects_unnormalized_q():
    with pytest.raises(ValueError, match="normalized"):
        categorical_variational_free_energy(
            torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])
        )


def test_expected_free_energy_decomposition_is_finite_and_informative():
    q_s = torch.tensor([0.5, 0.5], dtype=torch.float64)
    likelihood = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
    preferences = torch.tensor([0.5, 0.5], dtype=torch.float64)
    result = expected_free_energy_categorical(q_s, likelihood, preferences)
    assert torch.isfinite(result.value)
    assert float(result.risk) >= 0
    assert float(result.ambiguity) >= 0
    assert float(result.epistemic_value) > 0
    assert torch.allclose(result.predictive_observations, torch.tensor([0.55, 0.45], dtype=torch.float64))


def test_expected_free_energy_reports_infinite_risk_for_zero_preference():
    q_s = torch.tensor([1.0, 0.0], dtype=torch.float64)
    likelihood = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    preferences = torch.tensor([1.0, 0.0], dtype=torch.float64)
    result = expected_free_energy_categorical(q_s, likelihood, preferences)
    assert torch.isinf(result.risk) and result.risk > 0


def test_sinkhorn_singleton_matches_exact_squared_distance():
    source = torch.tensor([[0.0]], dtype=torch.float64)
    target = torch.tensor([[3.0]], dtype=torch.float64)
    mass = torch.tensor([1.0], dtype=torch.float64)
    result = sinkhorn_transport(source, target, mass, mass)
    assert result.converged
    assert torch.allclose(result.coupling, torch.ones(1, 1, dtype=torch.float64))
    assert torch.allclose(result.transport_cost_estimate, torch.tensor(9.0, dtype=torch.float64))


def test_sinkhorn_divergence_is_zero_for_identical_distributions():
    points = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
    mass = torch.tensor([0.25, 0.75], dtype=torch.float64)
    value = sinkhorn_divergence(points, points, mass, mass)
    assert abs(float(value)) < 1e-9


def test_sinkhorn_rejects_unnormalized_mass():
    points = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="sum to one"):
        sinkhorn_transport(
            points, points,
            torch.tensor([1.0, 1.0], dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
        )


def test_vsa_random_vectors_are_reproducible_and_bipolar():
    first = random_bipolar_hypervectors(4, 128, seed=17)
    second = random_bipolar_hypervectors(4, 128, seed=17)
    assert torch.equal(first, second)
    assert torch.all(torch.abs(first) == 1)


def test_vsa_binding_is_involutive_and_bundle_is_bipolar():
    a, b = random_bipolar_hypervectors(2, 64, seed=9)
    assert torch.equal(bind(bind(a, b), a), b)
    combined = bundle(a, b)
    assert torch.all(torch.abs(combined) == 1)
    tied = bundle(torch.tensor([1.0, -1.0]), torch.tensor([-1.0, 1.0]))
    assert torch.equal(tied, torch.ones(2))


def test_vsa_permutation_and_cosine_retrieval():
    vectors = random_bipolar_hypervectors(3, 32, seed=3)
    permutation = torch.randperm(32)
    shuffled = permute(vectors[0], permutation)
    assert torch.equal(shuffled, vectors[0][permutation])
    scores = cosine_similarity(vectors[0], vectors)
    assert float(scores[0]) == pytest.approx(1.0)
    assert torch.all(scores[1:] <= 1.0 + 1e-6)


def test_vsa_binding_rejects_non_bipolar_input():
    with pytest.raises(ValueError, match="bipolar"):
        bind(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0]))


def make_binary_causal_model():
    return FiniteCausalModel(
        cardinalities=(2, 2),
        parents=((), (0,)),
        conditional_tables=(
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64),
        ),
    )


def test_causal_joint_marginal_and_do_intervention_are_consistent():
    model = make_binary_causal_model()
    joint = model.joint()
    assert torch.allclose(joint.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(model.marginal(1), torch.tensor([0.55, 0.45], dtype=torch.float64))
    assert torch.allclose(
        model.marginal(1, interventions={0: 1}),
        torch.tensor([0.2, 0.8], dtype=torch.float64),
    )


def test_causal_posterior_conditions_on_observation():
    posterior = make_binary_causal_model().posterior(0, evidence={1: 1})
    assert torch.allclose(posterior, torch.tensor([1.0 / 9.0, 8.0 / 9.0], dtype=torch.float64))


def test_causal_posterior_rejects_zero_probability_evidence():
    model = FiniteCausalModel(
        cardinalities=(2, 2),
        parents=((), (0,)),
        conditional_tables=(
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64),
        ),
    )
    with pytest.raises(ValueError, match="zero probability"):
        model.posterior(0, evidence={1: 1})


def test_causal_model_rejects_non_topological_parent_reference():
    with pytest.raises(ValueError, match="earlier topological"):
        FiniteCausalModel(
            cardinalities=(2, 2),
            parents=((1,), ()),
            conditional_tables=(
                torch.ones(2, 2) / 2,
                torch.tensor([0.5, 0.5]),
            ),
        )


def test_causal_model_rejects_malformed_cpt_normalization():
    with pytest.raises(ValueError, match="sum to one"):
        FiniteCausalModel(
            cardinalities=(2,),
            parents=((),),
            conditional_tables=(torch.tensor([0.2, 0.2]),),
        )


def test_sheaf_rejects_missing_restriction_maps_for_nonempty_edge_set():
    with pytest.raises(TypeError, match="Every edge must provide"):
        build_graph_sheaf_coboundary(
            2, [(0, 1)], [1, 1], [1], [None], [None]
        )


def test_vsa_rejects_empty_hypervectors():
    with pytest.raises(ValueError, match="at least one symbol"):
        bind(torch.empty(0), torch.empty(0))


def test_causal_enumeration_has_an_explicit_state_space_cap():
    with pytest.raises(ValueError, match="exceeding max_joint_states"):
        FiniteCausalModel(
            cardinalities=(2, 2, 2),
            parents=((), (), ()),
            conditional_tables=(
                torch.tensor([0.5, 0.5]),
                torch.tensor([0.5, 0.5]),
                torch.tensor([0.5, 0.5]),
            ),
            max_joint_states=4,
        )


def test_sinkhorn_rejects_zero_dimensional_point_clouds():
    with pytest.raises(ValueError, match="Point clouds"):
        sinkhorn_transport(
            torch.empty((2, 0)),
            torch.empty((3, 0)),
            torch.tensor([0.5, 0.5]),
            torch.tensor([1/3, 1/3, 1/3]),
        )


def test_bayesian_lens_composition_export_and_zero_mass_semantics():
    prior = torch.tensor([0.4, 0.6], dtype=torch.float64)
    channel = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    lens = FiniteBayesianLens(prior, channel)
    assert torch.all(lens.disintegration.defined)
    posterior = lens.update(1)
    expected = torch.tensor([0.08, 0.54], dtype=torch.float64) / 0.62
    assert torch.allclose(posterior, expected)


def test_hodge_accepts_empty_cochain_space_with_vacuous_metric():
    empty = torch.empty((0, 2), dtype=torch.float64)
    laplacian = hodge_laplacian(empty, None)
    assert laplacian.shape == (0, 0)


def test_safety_projection_rejects_zero_dimensional_action_space():
    with pytest.raises(TypeError, match="non-empty"):
        project_onto_polyhedron(
            torch.empty(0, dtype=torch.float64),
            torch.empty((1, 0), dtype=torch.float64),
            torch.tensor([0.0], dtype=torch.float64),
        )


def test_single_halfspace_projection_rejects_empty_action_space():
    with pytest.raises(TypeError, match="non-empty"):
        project_onto_affine_halfspace(
            torch.empty(0, dtype=torch.float64),
            torch.empty(0, dtype=torch.float64),
            1.0,
        )


def test_single_halfspace_projection_rejects_nonfinite_normal():
    with pytest.raises(ValueError, match="normal must be finite"):
        project_onto_affine_halfspace(
            torch.zeros(2, dtype=torch.float64),
            torch.tensor([float("nan"), 1.0], dtype=torch.float64),
            1.0,
        )


def test_single_halfspace_projection_rejects_invalid_epsilon():
    with pytest.raises(ValueError, match="eps must be finite"):
        project_onto_affine_halfspace(
            torch.zeros(1, dtype=torch.float64),
            torch.ones(1, dtype=torch.float64),
            1.0,
            eps=float("inf"),
        )
