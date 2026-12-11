import pytest
import torch

from qmini.research.sm_aif import (
    build_graph_sheaf_coboundary,
    build_metriplectic_operators,
    hodge_laplacian,
    metriplectic_vector_field,
    project_onto_affine_halfspace,
    section_consistency_residual,
)


def test_graph_sheaf_coboundary_and_global_sections():
    identity = torch.eye(1, dtype=torch.float64)
    delta = build_graph_sheaf_coboundary(
        num_vertices=2,
        edges=[(0, 1)],
        vertex_stalk_dims=[1, 1],
        edge_stalk_dims=[1],
        tail_restrictions=[identity],
        head_restrictions=[identity],
    )
    assert torch.equal(delta, torch.tensor([[-1.0, 1.0]], dtype=torch.float64))
    assert float(section_consistency_residual(delta, torch.tensor([3.0, 3.0], dtype=torch.float64))) == pytest.approx(0.0, abs=1e-12)
    assert float(section_consistency_residual(delta, torch.tensor([3.0, 4.0], dtype=torch.float64))) == pytest.approx(1.0, abs=1e-12)


def test_graph_sheaf_accepts_nontrivial_restriction_maps():
    tail = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    head = torch.tensor([[0.5], [1.5]], dtype=torch.float64)
    delta = build_graph_sheaf_coboundary(
        num_vertices=2, edges=[(0, 1)], vertex_stalk_dims=[2, 1],
        edge_stalk_dims=[2], tail_restrictions=[tail], head_restrictions=[head],
    )
    section = torch.tensor([1.0, 2.0, 2.0], dtype=torch.float64)
    assert torch.allclose(delta @ section, head @ section[2:] - tail @ section[:2])


def test_hodge_laplacian_is_symmetric_positive_semidefinite():
    delta0 = torch.tensor([[-1.0, 1.0]], dtype=torch.float64)
    laplacian = hodge_laplacian(None, delta0)
    assert torch.allclose(laplacian, laplacian.T, atol=1e-12)
    assert torch.linalg.eigvalsh(laplacian).min() >= -1e-12
    assert torch.allclose(laplacian @ torch.ones(2, dtype=torch.float64),
                          torch.zeros(2, dtype=torch.float64), atol=1e-12)


def test_hodge_laplacian_rejects_invalid_cochain_composition():
    delta_previous = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    delta_current = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="Cochain condition"):
        hodge_laplacian(delta_previous, delta_current)


def test_metriplectic_projection_enforces_degeneracy_and_entropy_production():
    torch.manual_seed(19)
    dtype = torch.float64
    grad_energy = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=dtype)
    grad_entropy = torch.tensor([0.3, -0.7, 1.2, 2.0], dtype=dtype)
    raw = torch.randn(4, 4, dtype=dtype)
    skew = raw - raw.T
    factor = torch.randn(4, 3, dtype=dtype)
    operators = build_metriplectic_operators(grad_energy, grad_entropy, skew, factor)
    dz = metriplectic_vector_field(grad_energy, grad_entropy, operators)
    energy_rate = torch.dot(grad_energy, dz)
    entropy_rate = torch.dot(grad_entropy, dz)

    assert torch.allclose(operators.poisson.T, -operators.poisson, atol=1e-12)
    assert torch.allclose(operators.friction.T, operators.friction, atol=1e-12)
    assert torch.linalg.eigvalsh(operators.friction).min() >= -1e-10
    assert torch.allclose(operators.poisson @ grad_entropy, torch.zeros_like(grad_entropy), atol=1e-12)
    assert torch.allclose(operators.friction @ grad_energy, torch.zeros_like(grad_energy), atol=1e-12)
    assert abs(float(energy_rate)) <= 1e-10
    assert float(entropy_rate) >= -1e-10


def test_metriplectic_projection_rejects_non_skew_generator():
    grad = torch.tensor([1.0, 2.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="skew-symmetric"):
        build_metriplectic_operators(
            grad, torch.tensor([2.0, 1.0], dtype=torch.float64),
            torch.eye(2, dtype=torch.float64), torch.ones(2, 1, dtype=torch.float64),
        )


def test_affine_barrier_filter_projects_only_when_needed():
    nominal = torch.tensor([0.0, 2.0], dtype=torch.float64)
    normal = torch.tensor([1.0, 0.0], dtype=torch.float64)
    safe = project_onto_affine_halfspace(nominal, normal, 1.0)
    assert torch.allclose(safe, torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert torch.equal(project_onto_affine_halfspace(safe, normal, 1.0), safe)


def test_affine_barrier_filter_rejects_infeasible_zero_normal():
    with pytest.raises(ValueError, match="infeasible"):
        project_onto_affine_halfspace(torch.zeros(2), torch.zeros(2), 0.5)
