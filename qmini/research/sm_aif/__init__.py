"""Small, testable mathematical primitives inspired by SM-AIF.

This package deliberately exposes foundations only. It is not a complete
implementation of the proposed seven-pillar theory.
"""

from .metriplectic import (
    MetriplecticOperators,
    build_metriplectic_operators,
    metriplectic_vector_field,
)
from .safety import project_onto_affine_halfspace
from .sheaf import (
    build_graph_sheaf_coboundary,
    hodge_laplacian,
    section_consistency_residual,
)

__all__ = [
    "MetriplecticOperators",
    "build_graph_sheaf_coboundary",
    "build_metriplectic_operators",
    "hodge_laplacian",
    "metriplectic_vector_field",
    "project_onto_affine_halfspace",
    "section_consistency_residual",
]
