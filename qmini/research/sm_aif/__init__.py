"""Opt-in SM-AIF research primitives for Q-Mini.

These finite-dimensional reference implementations are separate from the
production model forward path and do not constitute the complete theory.
"""

from .bayesian import BayesianDisintegration, FiniteBayesianLens
from .causal import FiniteCausalModel
from .eprop import LIFEligibilityStep, lif_eprop_step
from .inference import (
    ExpectedFreeEnergy,
    VariationalFreeEnergy,
    categorical_variational_free_energy,
    expected_free_energy_categorical,
)
from .jump_diffusion import CompoundPoissonJumpSample, sample_tilted_compound_poisson
from .metriplectic import (
    MetriplecticOperators,
    build_metriplectic_operators,
    metriplectic_invariant_report,
    metriplectic_vector_field,
)
from .safety import project_onto_affine_halfspace, project_onto_polyhedron
from .sheaf import (
    build_graph_sheaf_coboundary,
    hodge_laplacian,
    section_consistency_residual,
)
from .vsa import bind, bundle, cosine_similarity, permute, random_bipolar_hypervectors
from .wasserstein import SinkhornResult, sinkhorn_divergence, sinkhorn_transport

__all__ = [
    "BayesianDisintegration",
    "CompoundPoissonJumpSample",
    "ExpectedFreeEnergy",
    "FiniteBayesianLens",
    "FiniteCausalModel",
    "LIFEligibilityStep",
    "MetriplecticOperators",
    "SinkhornResult",
    "VariationalFreeEnergy",
    "bind",
    "build_graph_sheaf_coboundary",
    "build_metriplectic_operators",
    "bundle",
    "categorical_variational_free_energy",
    "cosine_similarity",
    "expected_free_energy_categorical",
    "hodge_laplacian",
    "lif_eprop_step",
    "metriplectic_invariant_report",
    "metriplectic_vector_field",
    "permute",
    "project_onto_affine_halfspace",
    "project_onto_polyhedron",
    "random_bipolar_hypervectors",
    "sample_tilted_compound_poisson",
    "section_consistency_residual",
    "sinkhorn_divergence",
    "sinkhorn_transport",
]
