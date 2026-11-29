from __future__ import annotations

import math
from collections.abc import Sequence

import torch


_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def build_graph_sheaf_coboundary(
    num_vertices: int,
    edges: Sequence[tuple[int, int]],
    vertex_stalk_dims: Sequence[int],
    edge_stalk_dims: Sequence[int],
    tail_restrictions: Sequence[torch.Tensor],
    head_restrictions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Build degree-0 graph-sheaf coboundary (delta_0 x)_e=R_head*x_v-R_tail*x_u.

    This dense float32/float64 implementation is a small-complex reference,
    not a sparse large-graph or persistent-sheaf implementation.
    """
    if isinstance(num_vertices, bool) or not isinstance(num_vertices, int):
        raise TypeError("num_vertices must be an integer.")
    if num_vertices < 1:
        raise ValueError("num_vertices must be positive.")
    if len(vertex_stalk_dims) != num_vertices or len(edges) != len(edge_stalk_dims):
        raise ValueError("Vertex/edge dimensions do not match the supplied graph.")
    if not (len(edges) == len(tail_restrictions) == len(head_restrictions)):
        raise ValueError("Each edge requires two restriction maps.")
    for name, dims in (("vertex_stalk_dims", vertex_stalk_dims), ("edge_stalk_dims", edge_stalk_dims)):
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in dims):
            raise ValueError(f"{name} must contain positive integers.")

    if not edges:
        return torch.zeros((0, sum(vertex_stalk_dims)), dtype=torch.get_default_dtype())
    reference = next(
        (matrix for pair in zip(tail_restrictions, head_restrictions) for matrix in pair),
        None,
    )
    if reference is None:
        raise TypeError("Every edge must provide both tail and head restriction tensors.")
    if (
        not isinstance(reference, torch.Tensor)
        or reference.ndim != 2
        or reference.dtype not in _SUPPORTED_DTYPES
        or not torch.isfinite(reference).all()
    ):
        raise ValueError("Restriction maps must be finite rank-2 float32/float64 tensors.")

    device, dtype = reference.device, reference.dtype
    vertex_offsets = [0]
    for dim in vertex_stalk_dims:
        vertex_offsets.append(vertex_offsets[-1] + dim)
    edge_offsets = [0]
    for dim in edge_stalk_dims:
        edge_offsets.append(edge_offsets[-1] + dim)
    delta = torch.zeros((edge_offsets[-1], vertex_offsets[-1]), device=device, dtype=dtype)

    for index, (edge, edge_dim, tail_map, head_map) in enumerate(
        zip(edges, edge_stalk_dims, tail_restrictions, head_restrictions)
    ):
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise TypeError(f"Edge {index} must be a pair (tail, head).")
        tail, head = edge
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (tail, head)):
            raise TypeError(f"Edge {index} endpoints must be integers.")
        if not (0 <= tail < num_vertices and 0 <= head < num_vertices):
            raise ValueError(f"Edge {index} references an unknown vertex.")
        if tail == head:
            raise ValueError(f"Self-loop at edge {index} is not supported.")
        for map_name, matrix, expected_shape in (
            ("tail", tail_map, (edge_dim, vertex_stalk_dims[tail])),
            ("head", head_map, (edge_dim, vertex_stalk_dims[head])),
        ):
            if (
                not isinstance(matrix, torch.Tensor)
                or matrix.shape != expected_shape
                or matrix.dtype != dtype
                or matrix.device != device
                or not torch.isfinite(matrix).all()
            ):
                raise ValueError(f"{map_name} restriction map at edge {index} has invalid shape/dtype/device/values.")
        r0, r1 = edge_offsets[index:index + 2]
        u0, u1 = vertex_offsets[tail:tail + 2]
        v0, v1 = vertex_offsets[head:head + 2]
        delta[r0:r1, u0:u1] -= tail_map
        delta[r0:r1, v0:v1] += head_map
    return delta


def _validate_coboundary(name: str, matrix: torch.Tensor) -> None:
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
        raise TypeError(f"{name} must be a rank-2 tensor.")
    if matrix.dtype not in _SUPPORTED_DTYPES or not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite and float32/float64.")


def _metric_or_identity(
    name: str,
    metric: torch.Tensor | None,
    size: int,
    reference: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> torch.Tensor:
    if metric is None:
        return torch.eye(size, dtype=reference.dtype, device=reference.device)
    if (
        not isinstance(metric, torch.Tensor)
        or metric.shape != (size, size)
        or metric.device != reference.device
        or metric.dtype != reference.dtype
    ):
        raise ValueError(f"{name} must be a matching [{size}, {size}] metric tensor.")
    if not torch.isfinite(metric).all():
        raise ValueError(f"{name} must be finite.")
    if not torch.allclose(metric, metric.T, atol=atol, rtol=rtol):
        raise ValueError(f"{name} must be symmetric.")
    # The zero-dimensional inner product is vacuously positive-definite.
    if size == 0:
        return metric
    _, info = torch.linalg.cholesky_ex(metric)
    if int(info.max().detach().cpu()) != 0:
        raise ValueError(f"{name} must be positive definite.")
    return metric


def hodge_laplacian(
    coboundary_previous: torch.Tensor | None,
    coboundary_current: torch.Tensor | None,
    *,
    metric_previous: torch.Tensor | None = None,
    metric_current: torch.Tensor | None = None,
    metric_next: torch.Tensor | None = None,
    chain_atol: float = 1e-6,
    chain_rtol: float = 1e-5,
    metric_atol: float = 1e-7,
    metric_rtol: float = 1e-6,
) -> torch.Tensor:
    """Return a finite-dimensional degree-k Hodge Laplacian.

    For Euclidean inner products:
      Delta_k = delta_(k-1) delta_(k-1)^T + delta_k^T delta_k.
    For SPD Gram matrices H_(k-1), H_k, H_(k+1), transposes are replaced
    by metric adjoints. The weighted operator is self-adjoint in H_k and
    need not be symmetric in ordinary Euclidean coordinates.
    """
    if coboundary_previous is None and coboundary_current is None:
        raise ValueError("At least one adjacent coboundary map is required.")
    for name, value in (
        ("chain_atol", chain_atol), ("chain_rtol", chain_rtol),
        ("metric_atol", metric_atol), ("metric_rtol", metric_rtol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a finite non-negative number.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")
    if coboundary_previous is not None:
        _validate_coboundary("coboundary_previous", coboundary_previous)
    if coboundary_current is not None:
        _validate_coboundary("coboundary_current", coboundary_current)

    if coboundary_previous is not None and coboundary_current is not None:
        if (
            coboundary_previous.device != coboundary_current.device
            or coboundary_previous.dtype != coboundary_current.dtype
        ):
            raise ValueError("Adjacent coboundary maps must share device and dtype.")
        if coboundary_previous.shape[0] != coboundary_current.shape[1]:
            raise ValueError("Adjacent coboundary maps have incompatible cochain dimensions.")
        composition = coboundary_current @ coboundary_previous
        if not torch.allclose(composition, torch.zeros_like(composition), atol=chain_atol, rtol=chain_rtol):
            raise ValueError("Cochain condition delta_k @ delta_(k-1) = 0 is violated.")

    reference = coboundary_previous if coboundary_previous is not None else coboundary_current
    assert reference is not None
    current_dim = (
        coboundary_previous.shape[0]
        if coboundary_previous is not None
        else coboundary_current.shape[1]  # type: ignore[union-attr]
    )
    if coboundary_current is not None and coboundary_current.shape[1] != current_dim:
        raise ValueError("Coboundary maps act on different cochain spaces.")
    result = torch.zeros((current_dim, current_dim), dtype=reference.dtype, device=reference.device)

    if coboundary_previous is not None:
        h_prev = _metric_or_identity(
            "metric_previous", metric_previous, coboundary_previous.shape[1],
            reference, atol=metric_atol, rtol=metric_rtol,
        )
        h_curr = _metric_or_identity(
            "metric_current", metric_current, current_dim,
            reference, atol=metric_atol, rtol=metric_rtol,
        )
        adjoint_previous = torch.linalg.solve(h_prev, coboundary_previous.T @ h_curr)
        result = result + coboundary_previous @ adjoint_previous
    elif metric_previous is not None:
        raise ValueError("metric_previous is unused when coboundary_previous is absent.")

    if coboundary_current is not None:
        h_curr = _metric_or_identity(
            "metric_current", metric_current, current_dim,
            reference, atol=metric_atol, rtol=metric_rtol,
        )
        h_next = _metric_or_identity(
            "metric_next", metric_next, coboundary_current.shape[0],
            reference, atol=metric_atol, rtol=metric_rtol,
        )
        adjoint_current = torch.linalg.solve(h_curr, coboundary_current.T @ h_next)
        result = result + adjoint_current @ coboundary_current
    elif metric_next is not None:
        raise ValueError("metric_next is unused when coboundary_current is absent.")
    return result


def section_consistency_residual(
    coboundary_zero: torch.Tensor,
    section: torch.Tensor,
) -> torch.Tensor:
    """Return ||delta_0 x||_2, a local-to-global compatibility residual."""
    if not isinstance(coboundary_zero, torch.Tensor) or coboundary_zero.ndim != 2:
        raise TypeError("coboundary_zero must be a rank-2 tensor.")
    if not isinstance(section, torch.Tensor) or section.ndim != 1:
        raise TypeError("section must be a rank-1 tensor.")
    if coboundary_zero.shape[1] != section.numel():
        raise ValueError("Section size does not match the degree-0 cochain space.")
    if (
        coboundary_zero.dtype not in _SUPPORTED_DTYPES
        or section.dtype != coboundary_zero.dtype
        or coboundary_zero.device != section.device
    ):
        raise ValueError("Coboundary and section must share float32/float64 dtype and device.")
    if not torch.isfinite(coboundary_zero).all() or not torch.isfinite(section).all():
        raise ValueError("Coboundary and section must be finite.")
    return torch.linalg.vector_norm(coboundary_zero @ section)
