from __future__ import annotations

import torch


def _require_bipolar(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor.")
    if value.numel() < 1:
        raise ValueError(f"{name} must contain at least one symbol.")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite.")
    if not torch.all(torch.abs(value) == 1):
        raise ValueError(f"{name} must contain only bipolar {-1,+1} values.")


def random_bipolar_hypervectors(
    count: int,
    dimension: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate reproducible bipolar {-1,+1} hypervectors."""
    for name, value in (("count", count), ("dimension", dimension), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
    if count < 1 or dimension < 1 or seed < 0:
        raise ValueError("count/dimension must be positive and seed non-negative.")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Bipolar VSA reference vectors require float32 or float64.")
    target_device = torch.device(device)
    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)
    bits = torch.randint(0, 2, (count, dimension), generator=generator, device=target_device)
    return (bits.to(dtype=dtype) * 2.0) - 1.0


def bind(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """MAP binding by elementwise multiplication (equal bipolar shape required)."""
    if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
        raise TypeError("VSA operands must be tensors.")
    if first.shape != second.shape or first.device != second.device or first.dtype != second.dtype:
        raise ValueError("VSA operands must have identical shape, dtype and device.")
    if first.ndim < 1:
        raise ValueError("VSA operands must have at least one dimension.")
    _require_bipolar("first", first)
    _require_bipolar("second", second)
    return first * second


def bundle(*vectors: torch.Tensor) -> torch.Tensor:
    """Majority bundle for bipolar MAP vectors; exact ties map deterministically to +1."""
    if not vectors:
        raise ValueError("bundle requires at least one vector.")
    reference = vectors[0]
    _require_bipolar("reference", reference)
    for vector in vectors:
        if (
            not isinstance(vector, torch.Tensor)
            or vector.shape != reference.shape
            or vector.device != reference.device
            or vector.dtype != reference.dtype
        ):
            raise ValueError("All vectors must share shape, dtype and device.")
        _require_bipolar("vector", vector)
    summed = torch.stack(vectors, dim=0).sum(dim=0)
    return torch.where(summed < 0, -torch.ones_like(summed), torch.ones_like(summed))


def permute(vector: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Apply output[j] = vector[permutation[j]] along the final dimension."""
    if not isinstance(vector, torch.Tensor) or vector.ndim < 1:
        raise TypeError("vector must be a tensor with at least one dimension.")
    if not vector.is_floating_point() or not torch.isfinite(vector).all():
        raise ValueError("vector must be finite and floating point.")
    if (
        not isinstance(permutation, torch.Tensor)
        or permutation.ndim != 1
        or permutation.numel() != vector.shape[-1]
        or permutation.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("permutation must be an integer permutation of the final vector dimension.")
    if permutation.device != vector.device:
        raise ValueError("permutation and vector must share a device.")
    expected = torch.arange(vector.shape[-1], device=vector.device, dtype=permutation.dtype)
    if not torch.equal(torch.sort(permutation).values, expected):
        raise ValueError("permutation must contain each index exactly once.")
    return vector.index_select(-1, permutation.long())


def cosine_similarity(query: torch.Tensor, memories: torch.Tensor) -> torch.Tensor:
    """Return cosine similarities between one query [D] and memories [M,D]."""
    if (
        not isinstance(query, torch.Tensor)
        or not isinstance(memories, torch.Tensor)
        or query.ndim != 1
        or memories.ndim != 2
        or query.numel() < 1
        or memories.shape[0] < 1
        or memories.shape[1] != query.numel()
    ):
        raise ValueError("Expected query [D] and memories [M,D].")
    if (
        query.dtype not in (torch.float32, torch.float64)
        or memories.dtype != query.dtype
        or query.device != memories.device
        or not torch.isfinite(query).all()
        or not torch.isfinite(memories).all()
    ):
        raise ValueError("VSA retrieval tensors must be finite and share float32/float64 dtype/device.")
    denominator = torch.linalg.vector_norm(query) * torch.linalg.vector_norm(memories, dim=1)
    if bool((denominator <= 0).any().detach().cpu()):
        raise ValueError("Cosine similarity is undefined for zero-norm vectors.")
    return (memories @ query) / denominator
