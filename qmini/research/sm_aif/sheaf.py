from __future__ import annotations

from collections.abc import Sequence

import torch


def build_graph_sheaf_coboundary(
    num_vertices: int,
    edges: Sequence[tuple[int, int]],
    vertex_stalk_dims: Sequence[int],
    edge_stalk_dims: Sequence[int],
    tail_restrictions: Sequence[torch.Tensor],
    head_restrictions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Build the degree-0 coboundary for a finite graph cellular sheaf.

    For an oriented edge e=(u,v), the discrepancy is
    R_head x_v - R_tail x_u. The returned dense matrix has shape
    [sum(edge_stalk_dims), sum(vertex_stalk_dims)].

    This is a correctness/reference implementation for small complexes,
    not a sparse large-graph kernel.
    """
    if isinstance(num_vertices, bool) or not isinstance(num_vertices, int):
        raise TypeError("num_vertices must be an integer.")
    if num_vertices < 1:
        raise ValueError("num_vertices must be positive.")
    if len(vertex_stalk_dims) != num_vertices:
        raise ValueError("One vertex stalk dimension is required per vertex.")
    if len(edges) != len(edge_stalk_dims):
        raise ValueError("One edge stalk dimension is required per edge.")
    if not (len(edges) == len(tail_restrictions) == len(head_restrictions)):
        raise ValueError("Each edge requires two restriction maps.")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in vertex_stalk_dims):
        raise ValueError("Vertex stalk dimensions must be positive integers.")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in edge_stalk_dims):
        raise ValueError("Edge stalk dimensions must be positive integers.")

    reference = next(
        (matrix for pair in zip(tail_restrictions, head_restrictions) for matrix in pair),
        None,
    )
    if reference is None:
        return torch.zeros((0, sum(vertex_stalk_dims)), dtype=torch.get_default_dtype())
    if not isinstance(reference, torch.Tensor) or not reference.is_floating_point():
        raise TypeError("Restriction maps must be floating-point tensors.")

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
        if len(edge) != 2:
            raise ValueError(f"Edge {index} must be a pair (tail, head).")
        tail, head = edge
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (tail, head)):
            raise TypeError(f"Edge {index} endpoints must be integers.")
        if not (0 <= tail < num_vertices and 0 <= head < num_vertices):
            raise ValueError(f"Edge {index} references an unknown vertex.")
        if tail == head:
            raise ValueError(f"Self-loop at edge {index} is not supported.")
        if tail_map.shape != (edge_dim, vertex_stalk_dims[tail]):
            raise ValueError(f"Tail restriction map has the wrong shape at edge {index}.")
        if head_map.shape != (edge_dim, vertex_stalk_dims[head]):
            raise ValueError(f"Head restriction map has the wrong shape at edge {index}.")
        if (
            tail_map.device != device or head_map.device != device
            or tail_map.dtype != dtype or head_map.dtype != dtype
        ):
            raise ValueError("All restriction maps must share device and dtype.")
        if not torch.isfinite(tail_map).all() or not torch.isfinite(head_map).all():
            raise ValueError("Restriction maps must be finite.")

        row_start, row_end = edge_offsets[index:index + 2]
        tail_start, tail_end = vertex_offsets[tail:tail + 2]
        head_start, head_end = vertex_offsets[head:head + 2]
        delta[row_start:row_end, tail_start:tail_end] -= tail_map
        delta[row_start:row_end, head_start:head_end] += head_map
    return delta


def hodge_laplacian(
    coboundary_previous: torch.Tensor | None,
    coboundary_current: torch.Tensor | None,
    *,
    chain_atol: float = 1e-6,
    chain_rtol: float = 1e-5,
) -> torch.Tensor:
    """Return Delta_k = delta_(k-1) delta_(k-1)^T + delta_k^T delta_k.

    If both adjacent maps are supplied, the cochain condition
    delta_k @ delta_(k-1) = 0 is checked. This finite-dimensional routine
    does not implement filtered/persistent sheaf Laplacians.
    """
    if coboundary_previous is None and coboundary_current is None:
        raise ValueError("At least one adjacent coboundary map is required.")
    for name, matrix in (
        ("coboundary_previous", coboundary_previous),
        ("coboundary_current", coboundary_current),
    ):
        if matrix is not None:
            if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
                raise TypeError(f"{name} must be a rank-2 tensor.")
            if not matrix.is_floating_point() or not torch.isfinite(matrix).all():
                raise ValueError(f"{name} must be finite and floating point.")

    if coboundary_previous is not None and coboundary_current is not None:
        if (
            coboundary_previous.device != coboundary_current.device
            or coboundary_previous.dtype != coboundary_current.dtype
        ):
            raise ValueError("Adjacent coboundary maps must share device and dtype.")
        if coboundary_previous.shape[0] != coboundary_current.shape[1]:
            raise ValueError("Adjacent coboundary maps have incompatible dimensions.")
        composition = coboundary_current @ coboundary_previous
        if not torch.allclose(
            composition, torch.zeros_like(composition),
            atol=chain_atol, rtol=chain_rtol,
        ):
            raise ValueError("Cochain condition delta_k @ delta_(k-1) = 0 is violated.")

    if coboundary_previous is not None:
        dimension = coboundary_previous.shape[0]
        result = coboundary_previous @ coboundary_previous.transpose(-1, -2)
    else:
        assert coboundary_current is not None
        dimension = coboundary_current.shape[1]
        result = coboundary_current.transpose(-1, -2) @ coboundary_current
    if coboundary_current is not None:
        if coboundary_current.shape[1] != dimension:
            raise ValueError("Coboundary maps act on different cochain spaces.")
        result = result + coboundary_current.transpose(-1, -2) @ coboundary_current
    return 0.5 * (result + result.transpose(-1, -2))


def section_consistency_residual(
    coboundary_zero: torch.Tensor,
    section: torch.Tensor,
) -> torch.Tensor:
    """Return ||delta_0 x||_2, a local-to-global compatibility residual."""
    if coboundary_zero.ndim != 2 or section.ndim != 1:
        raise ValueError("Expected a rank-2 coboundary and rank-1 section.")
    if coboundary_zero.shape[1] != section.numel():
        raise ValueError("Section size does not match the degree-0 cochain space.")
    if coboundary_zero.device != section.device or coboundary_zero.dtype != section.dtype:
        raise ValueError("Coboundary and section must share device and dtype.")
    return torch.linalg.vector_norm(coboundary_zero @ section)
