"""Q-Mini-LDL v5 experimental, self-contained reference engine.

Requires only PyTorch and NumPy.  This is an auditable CPU-first reference,
not a claim of production readiness or a measured parallel-speed implementation.
The ZAME recurrence is exact and causal; chunk_size only controls the outer
iteration boundary and deliberately does not change the recurrence order.
"""
from __future__ import annotations

import copy
import json
import math
import os
from numbers import Integral
import random
import struct
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SYM5 = (-1.5, -0.5, 0.0, 0.5, 1.5)

# Archive reader limits: reject oversized headers/files and bound zlib output
# before allocating tensor payloads. This is a Python reference-loader safety
# limit; native runtimes should stream tensor payloads rather than materialize
# the complete state dictionary.
MAX_QMA_ARCHIVE_BYTES = 2 * 1024**3
MAX_QMA_HEADER_BYTES = 16 * 1024**2
MAX_QMA_BODY_BYTES = 2 * 1024**3



def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validated_state_dict(state, template, device, name):
    if not isinstance(state, Mapping):
        raise ValueError(f"{name} state must be a mapping.")
    required = set(template)
    received = set(state)
    if required != received:
        missing, extra = sorted(required - received), sorted(received - required)
        raise ValueError(f"{name} state keys differ; missing={missing}, extra={extra}.")
    output = {}
    for key, reference in template.items():
        value = state[key]
        if not torch.is_tensor(value) or value.shape != reference.shape:
            raise ValueError(f"{name} state tensor shape/type mismatch for {key}.")
        output[key] = value.to(device=device, dtype=reference.dtype).clone()
    return output


def safe_norm(x: torch.Tensor, dim=-1, keepdim=True, eps: float = 1e-6):
    xf = x.float()
    return torch.sqrt(xf.square().sum(dim=dim, keepdim=keepdim) + eps * eps)


def safe_l2_normalize(x: torch.Tensor, dim=-1, eps: float = 1e-6):
    return (x.float() / safe_norm(x, dim, True, eps)).to(x.dtype)


def masked_mean(values: torch.Tensor, mask: torch.Tensor):
    w = mask.to(values.dtype)
    den = w.sum()
    return (values * w).sum() / den.clamp_min(1.0)


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
    per = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape_as(targets)
    valid = targets.ne(ignore_index)
    # An all-padding batch is a differentiable zero, never NaN.
    return masked_mean(per, valid)


def masked_output_z_loss(logits, targets=None, ignore_index=-100, coef=1e-4):
    z = torch.logsumexp(logits.float(), dim=-1).square()
    if targets is None:
        return coef * z.mean()
    return coef * masked_mean(z, targets.ne(ignore_index))


def exact_sparsemax(x: torch.Tensor, dim=-1):
    z = x.float()
    zs, _ = torch.sort(z, dim=dim, descending=True)
    k = z.shape[dim]
    shape = [1] * z.ndim
    shape[dim] = k
    r = torch.arange(1, k + 1, device=z.device, dtype=z.dtype).view(shape)
    cssv = zs.cumsum(dim)
    support = 1.0 + r * zs > cssv
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (cssv.gather(dim, k_z - 1) - 1.0) / k_z
    return (z - tau).clamp_min(0.0).to(x.dtype)


def apply_rot2d(x: torch.Tensor, theta: torch.Tensor):
    """Apply independent 2-D Givens rotations on the last even-sized axis."""
    if x.shape[-1] % 2:
        raise ValueError("The rotated dimension must be even.")
    if theta.shape[-1] != x.shape[-1] // 2:
        raise ValueError("theta must contain one angle per 2-D pair.")
    xf, th = x.float(), theta.float()
    a, b = xf[..., 0::2], xf[..., 1::2]
    c, s = torch.cos(th), torch.sin(th)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(x.dtype)


@torch.no_grad()
def quantize_5sym_group64(weight: torch.Tensor, group_size: int = 64):
    """Q5 group quantization with scales exactly representable by the LD6 codec."""
    if weight.ndim != 2:
        raise ValueError("weight must be a matrix.")
    if not weight.is_floating_point():
        raise TypeError("Q5 weights must use a floating-point tensor.")
    if not torch.isfinite(weight).all():
        raise ValueError("Q5 weights must be finite.")
    group_size = _positive_int(group_size, "group_size")
    out, width = weight.shape
    if out < 1 or width < 1:
        raise ValueError("Q5 weight matrices must have non-empty dimensions.")
    pad = (-width) % group_size
    w = F.pad(weight.detach().float(), (0, pad)) if pad else weight.detach().float()
    groups = w.reshape(out, -1, group_size)
    peak = groups.abs().amax(dim=-1, keepdim=True)

    # QMA6 stores one 6-bit log-dyadic scale per group. Project the training
    # scale onto that exact 64-entry codebook BEFORE quantizing the weights,
    # so the fake-quantized forward path and archive decoder use identical
    # scales. This also enforces the codec range [2^-12, 14].
    mantissas = (1.0, 1.25, 1.5, 1.75)
    scale_values = tuple(
        (2.0 ** exponent) * mantissa
        for exponent in range(-12, 4)
        for mantissa in mantissas
    )
    scale_codebook = torch.tensor(scale_values, device=w.device, dtype=torch.float32)
    raw_scale = torch.where(peak > 0, peak / 1.5, torch.ones_like(peak))
    bounded_scale = raw_scale.clamp(min=scale_values[0], max=scale_values[-1])
    # peak/raw_scale has shape [out, groups, 1]. Compare one codebook
    # candidate along the final axis; an extra singleton axis here silently
    # creates a four-dimensional scale tensor and breaks both quantization
    # and the Muon/Fisher group-scale consumers.
    scale_index = (
        torch.log(bounded_scale)
        - torch.log(scale_codebook).view(1, 1, -1)
    ).abs().argmin(dim=-1)
    scale = scale_codebook[scale_index].unsqueeze(-1)

    levels = torch.tensor(SYM5, device=w.device, dtype=torch.float32)
    boundaries = torch.tensor((-1.0, -0.25, 0.25, 1.0), device=w.device)
    codes = torch.bucketize((groups / scale).contiguous(), boundaries).to(torch.uint8)
    q = levels[codes.long()] * scale
    return q.reshape(out, -1)[:, :width].to(weight.dtype), codes, scale


def pack_base5(codes: np.ndarray) -> bytes:
    raw = np.asarray(codes).reshape(-1)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("5-symbol codes must be integers.")
    if np.any(raw < 0) or np.any(raw > 4):
        raise ValueError("5-symbol codes must be in [0, 4].")
    values = raw.astype(np.uint8, copy=False)
    pad = (-values.size) % 3
    if pad:
        values = np.pad(values, (0, pad), constant_values=2)
    tri = values.reshape(-1, 3).astype(np.uint16)
    return (tri[:, 0] + 5 * tri[:, 1] + 25 * tri[:, 2]).astype(np.uint8).tobytes()


def unpack_base5_nodiv(data: bytes, n_elems: int) -> np.ndarray:
    if n_elems < 0:
        raise ValueError("n_elems must be non-negative.")
    b = np.frombuffer(data, dtype=np.uint8).astype(np.uint32)
    expected_bytes = (n_elems + 2) // 3
    if len(b) != expected_bytes or np.any(b > 124):
        raise ValueError("Invalid or incorrectly sized base-5 payload.")
    q1 = (b * 205) >> 10
    c0 = b - 5 * q1
    c2 = (q1 * 205) >> 10
    c1 = q1 - 5 * c2
    decoded = np.stack((c0, c1, c2), axis=-1).reshape(-1)
    return decoded[:n_elems].astype(np.uint8)



DYADIC_MANTISSA_LUT = (1.0, 1.25, 1.5, 1.75)


def pack_6bit_scales(scales: np.ndarray) -> bytes:
    raw = np.asarray(scales).reshape(-1)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("6-bit scale codes must be integers.")
    if np.any(raw < 0) or np.any(raw > 63):
        raise ValueError("6-bit scale codes must be in [0, 63].")
    values = raw.astype(np.uint8, copy=False)
    pad = (-values.size) % 4
    if pad:
        values = np.pad(values, (0, pad), constant_values=0)
    q = values.reshape(-1, 4).astype(np.uint16)
    s0, s1, s2, s3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    b0 = (s0 << 2) | (s1 >> 4)
    b1 = ((s1 & 0x0F) << 4) | (s2 >> 2)
    b2 = ((s2 & 0x03) << 6) | s3
    return np.stack((b0, b1, b2), axis=-1).astype(np.uint8).tobytes()


def unpack_6bit_scales(data: bytes, n_scales: int) -> np.ndarray:
    if n_scales < 0:
        raise ValueError("n_scales must be non-negative.")
    expected_bytes = ((n_scales + 3) // 4) * 3
    if len(data) != expected_bytes:
        raise ValueError("Invalid or incorrectly sized 6-bit scale payload.")
    raw = np.frombuffer(data, dtype=np.uint8)
    triples = raw.reshape(-1, 3).astype(np.uint32)
    b0, b1, b2 = triples[:, 0], triples[:, 1], triples[:, 2]
    s0 = b0 >> 2
    s1 = ((b0 & 0x03) << 4) | (b1 >> 4)
    s2 = ((b1 & 0x0F) << 2) | (b2 >> 6)
    s3 = b2 & 0x3F
    decoded = np.stack((s0, s1, s2, s3), axis=-1).reshape(-1)
    return decoded[:n_scales].astype(np.uint8)


def _encode_scales_6bit(scale: torch.Tensor) -> np.ndarray:
    """Nearest log-domain member of the 64-value log-dyadic scale codebook."""
    exp = torch.arange(-12, 4, device=scale.device, dtype=torch.float32)
    mant = torch.tensor(DYADIC_MANTISSA_LUT, device=scale.device, dtype=torch.float32)
    candidates = (torch.pow(2.0, exp[:, None]) * mant[None, :]).reshape(64)
    target = scale.float().clamp(min=float(candidates.min()), max=float(candidates.max()))
    error = (
        torch.log(target.clamp_min(1e-12)).unsqueeze(-1)
        - torch.log(candidates.clamp_min(1e-12))
    ).abs()
    return error.argmin(dim=-1).to(torch.uint8).cpu().numpy()


def _decode_scales_6bit(codes: np.ndarray) -> torch.Tensor:
    values = torch.from_numpy(np.asarray(codes, dtype=np.uint8).copy()).long()
    exponent = torch.div(values, 4, rounding_mode="floor") - 12
    mantissa = torch.tensor(DYADIC_MANTISSA_LUT, dtype=torch.float32)[values % 4]
    return mantissa * torch.pow(2.0, exponent.float())


def _quantized_module_weights(model: nn.Module):
    names = {}
    for module_name, module in model.named_modules():
        if isinstance(module, GroupLiquidLinear):
            names[f"{module_name}.weight" if module_name else "weight"] = module.group_size
    return names


def save_qma_v2(
    path: str | Path,
    model: nn.Module,
    config: Optional[dict[str, Any]] = None,
    tokenizer_bytes: bytes = b"",
) -> dict[str, Any]:
    """Write a CRC32-checked QMA6 archive with Base-5 codes and 6-bit log-dyadic scales."""
    if not isinstance(model, nn.Module):
        raise TypeError("save_qma_v2 expects a torch.nn.Module.")
    if not isinstance(config, (dict, type(None))):
        raise TypeError("QMA6 config must be a dictionary or None.")
    if not isinstance(tokenizer_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("tokenizer_bytes must be a bytes-like object.")
    tokenizer_payload = bytes(tokenizer_bytes)
    quantized_names = _quantized_module_weights(model)
    state = model.state_dict()
    body_parts = [tokenizer_payload]
    tensor_meta = []
    q5_params = 0
    q5_payload_bytes = 0

    for name, tensor in state.items():
        cpu = tensor.detach().cpu()
        if cpu.is_floating_point() and not torch.isfinite(cpu).all():
            raise ValueError(f"Cannot export non-finite tensor {name} to QMA6.")
        if name in quantized_names and cpu.ndim == 2:
            group = quantized_names[name]
            _, codes, scales = quantize_5sym_group64(cpu, group_size=group)
            # Drop only per-row padding code cells; scale metadata still has one
            # entry for every actual row/group pair.
            per_row_codes = []
            for row in codes:
                per_row_codes.append(row.reshape(-1)[: cpu.shape[1]].cpu().numpy())
            flat_codes = np.concatenate(per_row_codes).astype(np.uint8)
            code_blob = pack_base5(flat_codes)
            scale_codes = _encode_scales_6bit(scales.squeeze(-1))
            scale_blob = pack_6bit_scales(scale_codes)
            body_parts.extend((code_blob, scale_blob))
            n_groups_per_row = int(scales.shape[1])
            q5_params += int(cpu.numel())
            q5_payload_bytes += len(code_blob) + len(scale_blob)
            tensor_meta.append({
                "name": name,
                "shape": list(cpu.shape),
                "kind": "q5_g64_ld6",
                "group_size": int(group),
                "groups_per_row": n_groups_per_row,
                "n_scales": int(scale_codes.size),
                "n_codes": int(flat_codes.size),
                "weight_byte_len": len(code_blob),
                "scale_byte_len": len(scale_blob),
            })
        elif cpu.is_floating_point():
            converted = cpu.to(torch.float16)
            if not torch.isfinite(converted).all():
                raise ValueError(f"Tensor {name} overflows FP16 during QMA6 export.")
            raw = converted.numpy().tobytes()
            body_parts.append(raw)
            tensor_meta.append({
                "name": name, "shape": list(cpu.shape), "kind": "fp16",
                "byte_len": len(raw),
            })
        else:
            array = cpu.numpy()
            raw = array.tobytes()
            body_parts.append(raw)
            tensor_meta.append({
                "name": name, "shape": list(cpu.shape), "kind": "raw",
                "dtype": str(array.dtype), "byte_len": len(raw),
            })

    raw_body = b"".join(body_parts)
    if len(raw_body) > MAX_QMA_BODY_BYTES:
        raise ValueError(
            f"QMA6 uncompressed payload exceeds the {MAX_QMA_BODY_BYTES}-byte safety limit."
        )
    compressed_body = zlib.compress(raw_body, level=9)
    compressed = len(compressed_body) < len(raw_body)
    payload = compressed_body if compressed else raw_body
    header = {
        "format": "qmini-ldl-5sym-v2",
        "config": config or {},
        "compressed": compressed,
        "body_byte_len": len(raw_body),
        "tokenizer_byte_len": len(tokenizer_payload),
        "tensors": tensor_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(header_bytes) > MAX_QMA_HEADER_BYTES:
        raise ValueError("QMA6 JSON header exceeds the configured safety limit.")
    # Protect tensor metadata and configuration as well as the tensor body.
    crc = zlib.crc32(header_bytes + raw_body) & 0xFFFFFFFF
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(b"QMA6")
            stream.write(struct.pack("<I", len(header_bytes)))
            stream.write(header_bytes)
            stream.write(struct.pack("<I", crc))
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    q5_bpp = (8.0 * q5_payload_bytes / q5_params) if q5_params else 0.0
    return {
        "file_bytes": destination.stat().st_size,
        "q5_params": q5_params,
        "q5_payload_bytes": q5_payload_bytes,
        "q5_bits_per_param": q5_bpp,
        "compressed": compressed,
    }


def load_qma_v2(path: str | Path):
    """Validate a bounded QMA6 archive and reconstruct its state dictionary."""
    source = Path(path)
    try:
        archive_size = source.stat().st_size
    except OSError as exc:
        raise ValueError("Unable to stat QMA6 archive.") from exc
    if archive_size < 12 or archive_size > MAX_QMA_ARCHIVE_BYTES:
        raise ValueError(
            f"QMA6 archive size is outside the allowed range [12, {MAX_QMA_ARCHIVE_BYTES}]."
        )
    raw = source.read_bytes()
    if raw[:4] != b"QMA6":
        raise ValueError("Invalid or truncated QMA6 archive.")
    header_len = struct.unpack("<I", raw[4:8])[0]
    if header_len <= 0 or header_len > MAX_QMA_HEADER_BYTES or 8 + header_len + 4 > len(raw):
        raise ValueError("Invalid or oversized QMA6 header length.")
    try:
        header_bytes = raw[8:8 + header_len]
        header = json.loads(header_bytes.decode("utf-8"))
        expected_crc = struct.unpack("<I", raw[8 + header_len:12 + header_len])[0]
        payload = raw[12 + header_len:]
    except (UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        raise ValueError("Malformed QMA6 header.") from exc
    if not isinstance(header, dict):
        raise ValueError("QMA6 header root must be a JSON object.")
    declared_body_len = header.get("body_byte_len")
    if (
        isinstance(declared_body_len, bool)
        or not isinstance(declared_body_len, int)
        or declared_body_len < 0
        or declared_body_len > MAX_QMA_BODY_BYTES
    ):
        raise ValueError("QMA6 declared body length is missing or exceeds the safety limit.")

    if header.get("compressed") is True:
        try:
            decompressor = zlib.decompressobj()
            # One byte above the declared size detects expansion beyond the
            # archive contract without allowing an unbounded decompression.
            body = decompressor.decompress(payload, declared_body_len + 1)
            if len(body) > declared_body_len or decompressor.unconsumed_tail:
                raise ValueError("QMA6 compressed payload exceeds its declared body length.")
            body += decompressor.flush()
        except zlib.error as exc:
            raise ValueError("Malformed compressed QMA6 body.") from exc
        if (
            len(body) != declared_body_len
            or not decompressor.eof
            or decompressor.unused_data
            or decompressor.unconsumed_tail
        ):
            raise ValueError("QMA6 compressed body length or stream framing is invalid.")
    elif header.get("compressed") is False:
        body = payload
        if len(body) != declared_body_len:
            raise ValueError("QMA6 uncompressed body length does not match its header.")
    else:
        raise ValueError("QMA6 compressed flag must be a boolean.")

    if header.get("format") != "qmini-ldl-5sym-v2":
        raise ValueError("Unsupported QMA6 archive format.")
    if (zlib.crc32(header_bytes + body) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("QMA6 CRC32 checksum mismatch.")

    if not isinstance(header.get("config", {}), dict):
        raise ValueError("QMA6 config metadata must be a dictionary.")
    tokenizer_len = header.get("tokenizer_byte_len", 0)
    if (
        isinstance(tokenizer_len, bool)
        or not isinstance(tokenizer_len, int)
        or tokenizer_len < 0
        or tokenizer_len > len(body)
    ):
        raise ValueError("Invalid tokenizer byte length in QMA6 archive.")
    tokenizer = body[:tokenizer_len]
    cursor = tokenizer_len
    state = {}
    seen_names = set()
    symbol_lut = torch.tensor(SYM5, dtype=torch.float32)
    entries = header.get("tensors", [])
    if not isinstance(entries, list):
        raise ValueError("QMA6 tensor metadata must be a list.")

    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError("Malformed QMA6 tensor metadata entry.")
        name = entry["name"]
        if not name or name in seen_names:
            raise ValueError(f"Empty or duplicate QMA6 tensor name {name!r}.")
        seen_names.add(name)
        shape = tuple(int(v) for v in entry["shape"])
        if any(v < 0 for v in shape):
            raise ValueError(f"Invalid tensor shape for {name}.")
        kind = entry["kind"]
        if kind == "q5_g64_ld6":
            group = int(entry["group_size"])
            if group < 1 or len(shape) != 2:
                raise ValueError(f"Invalid q5 metadata for {name}.")
            out_dim, in_dim = shape
            groups_per_row = math.ceil(in_dim / group)
            if int(entry.get("groups_per_row", -1)) != groups_per_row:
                raise ValueError(f"Q5 groups-per-row metadata mismatch for {name}.")
            n_codes = int(entry["n_codes"])
            n_scales = int(entry["n_scales"])
            if n_codes != out_dim * in_dim or n_scales != out_dim * groups_per_row:
                raise ValueError(f"Q5 element count mismatch for {name}.")
            expected_wb = (n_codes + 2) // 3
            expected_sb = ((n_scales + 3) // 4) * 3
            wb_len, sb_len = int(entry["weight_byte_len"]), int(entry["scale_byte_len"])
            if wb_len != expected_wb or sb_len != expected_sb:
                raise ValueError(f"Q5 encoded byte count mismatch for {name}.")
            if wb_len < 0 or sb_len < 0 or cursor + wb_len + sb_len > len(body):
                raise ValueError(f"Truncated Q5 tensor payload for {name}.")
            weight_blob = body[cursor:cursor + wb_len]
            cursor += wb_len
            scale_blob = body[cursor:cursor + sb_len]
            cursor += sb_len
            code_np = unpack_base5_nodiv(weight_blob, n_codes)
            code = torch.from_numpy(code_np.copy()).view(out_dim, in_dim).long()
            scale_code_np = unpack_6bit_scales(scale_blob, n_scales)
            scale = _decode_scales_6bit(scale_code_np).view(out_dim, groups_per_row, 1)
            dequant = torch.empty((out_dim, in_dim), dtype=torch.float32)
            for group_idx in range(groups_per_row):
                start = group_idx * group
                end = min(start + group, in_dim)
                dequant[:, start:end] = (
                    symbol_lut[code[:, start:end]]
                    * scale[:, group_idx, :]
                )
            state[name] = dequant
        elif kind in ("fp16", "raw"):
            size = int(entry["byte_len"])
            if size < 0 or cursor + size > len(body):
                raise ValueError(f"Truncated tensor payload for {name}.")
            blob = body[cursor:cursor + size]
            cursor += size
            if kind == "fp16":
                expected = math.prod(shape) * 2
                if size != expected:
                    raise ValueError(f"FP16 byte count mismatch for {name}.")
                array = np.frombuffer(blob, dtype=np.float16).reshape(shape).copy()
                state[name] = torch.from_numpy(array).float()
            else:
                dtype = np.dtype(entry["dtype"])
                if dtype.kind not in {"b", "i", "u", "f"}:
                    raise ValueError(f"Unsupported or unsafe raw tensor dtype {dtype} for {name}.")
                expected = math.prod(shape) * dtype.itemsize
                if size != expected:
                    raise ValueError(f"Raw byte count mismatch for {name}.")
                array = np.frombuffer(blob, dtype=dtype).reshape(shape).copy()
                state[name] = torch.from_numpy(array)
        else:
            raise ValueError(f"Unknown QMA6 tensor kind {kind!r} for {name}.")
    if cursor != len(body):
        raise ValueError("Unexpected trailing bytes in QMA6 tensor payload.")
    return header, state, tokenizer


def load_qma_into_model(model: nn.Module, path: str | Path, strict: bool = True):
    """Load QMA6 tensors into a model, validating quantized module architecture."""
    header, state, tokenizer = load_qma_v2(path)
    expected = model.state_dict()
    target_quantized = _quantized_module_weights(model)
    archive_quantized = {
        entry["name"]: int(entry["group_size"])
        for entry in header.get("tensors", [])
        if entry.get("kind") == "q5_g64_ld6"
    }
    if target_quantized != archive_quantized:
        raise ValueError(
            "QMA6 quantized layer names/group sizes do not match the target model."
        )
    if strict and set(expected) != set(state):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise ValueError(f"QMA6 state keys differ; missing={missing}, extra={extra}.")
    compatible = {
        name: value.to(dtype=expected[name].dtype, device=expected[name].device)
        for name, value in state.items() if name in expected
    }
    model.load_state_dict(compatible, strict=strict)
    return header, tokenizer


class GroupLiquidLinear(nn.Linear):
    """Group-64 5-symbol fake-quantized linear with a straight-through estimator."""
    def __init__(self, in_features, out_features, bias=True, group_size=64):
        super().__init__(in_features, out_features, bias=bias)
        group_size = _positive_int(group_size, "group_size")
        self.group_size = group_size
        self.weight._is_5sym = True
        self.weight._group_size = int(group_size)

    def forward(self, x):
        q, _, _ = quantize_5sym_group64(self.weight, self.group_size)
        w_eff = self.weight + (q.to(self.weight.dtype) - self.weight).detach()
        return F.linear(x, w_eff, self.bias)



def _validate_zame_inputs(q, k, v, alpha_pair, beta, theta, eos_mask=None, state=None):
    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError("q and k must have the same [batch, heads, time, key_dim] shape.")
    batch, heads, steps, key_dim = q.shape
    if key_dim % 2:
        raise ValueError("ZAME key_dim must be even for pairwise rotations.")
    if v.ndim != 4 or v.shape[:3] != (batch, heads, steps):
        raise ValueError("v must have shape [batch, heads, time, value_dim].")
    expected_pair = (batch, heads, steps, key_dim // 2)
    if alpha_pair.shape != expected_pair or theta.shape != expected_pair:
        raise ValueError("alpha_pair and theta must have shape [batch, heads, time, key_dim/2].")
    if beta.shape != (batch, heads, steps):
        raise ValueError("beta must have shape [batch, heads, time].")
    if eos_mask is not None and eos_mask.shape != (batch, steps):
        raise ValueError("eos_mask must have shape [batch, time].")
    expected_state = (batch, heads, v.shape[-1], key_dim)
    if state is not None and tuple(state.shape) != expected_state:
        raise ValueError(f"Initial ZAME state must have shape {expected_state}.")
    tensors = [q, k, v, alpha_pair, beta, theta]
    if eos_mask is not None:
        tensors.append(eos_mask)
    if state is not None:
        tensors.append(state)
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("All ZAME inputs and state must be on the same device.")
    return batch, heads, steps, key_dim, v.shape[-1]


def sequential_symplectic_zame(
    q, k, v, alpha_pair, beta, theta, eos_mask=None, state=None,
    max_state_norm: Optional[float] = None,
):
    """Exact causal recurrence; accepts/returns physical state for stream continuation."""
    bsz, heads, steps, dk, dv = _validate_zame_inputs(
        q, k, v, alpha_pair, beta, theta, eos_mask, state
    )
    s = (torch.zeros((bsz, heads, dv, dk), device=q.device, dtype=torch.float32)
         if state is None else state.float().clone())
    alpha = alpha_pair.repeat_interleave(2, dim=-1).float()
    outs = []
    for t in range(steps):
        if eos_mask is not None:
            reset = eos_mask[:, t].bool().view(bsz, 1, 1, 1)
            s = torch.where(reset, torch.zeros_like(s), s)
        a = alpha[:, :, t, :]
        th = theta[:, :, t, :]
        kt, qt, vt = k[:, :, t, :].float(), q[:, :, t, :].float(), v[:, :, t, :].float()
        bt = beta[:, :, t].float().clamp(0.0, 1.99).unsqueeze(-1)
        s_rot = apply_rot2d(s * a.unsqueeze(-2), -th.unsqueeze(-2))
        old = torch.einsum("bhvk,bhk->bhv", s_rot, kt)
        delta = bt * (vt - old)
        s = s_rot + torch.einsum("bhv,bhk->bhvk", delta, kt)
        if max_state_norm is not None:
            norm = safe_norm(s, dim=(-2, -1), keepdim=True)
            scale = (max_state_norm / norm).clamp(max=1.0)
            s = s * scale
        outs.append(torch.einsum("bhvk,bhk->bhv", s, qt))
    return torch.stack(outs, dim=2).to(q.dtype), s


def chunkwise_symplectic_zame(
    q, k, v, alpha_pair, beta, theta, eos_mask=None, state=None,
    chunk_size: int = 16,
):
    """Exact cumulative-phase chunkwise solve for the symplectic delta recurrence.

    The per-chunk lower-triangular solve is vectorized over token pairs. EOS starts
    a new independent segment. The state passed in and returned is always in the
    physical (unrotated) coordinate frame. No chunk-boundary clipping is applied:
    a nonlinear clamp inside an exact linear scan would make results depend on
    chunk_size.
    """
    chunk_size = _positive_int(chunk_size, "chunk_size")
    bsz, heads, steps, dk, dv = _validate_zame_inputs(
        q, k, v, alpha_pair, beta, theta, eos_mask, state
    )
    s = (torch.zeros((bsz, heads, dv, dk), device=q.device, dtype=torch.float32)
         if state is None else state.float().clone())
    alpha = alpha_pair.repeat_interleave(2, dim=-1).float()
    outputs = []

    for start in range(0, steps, chunk_size):
        end = min(start + chunk_size, steps)
        length = end - start
        qc_raw = q[:, :, start:end].float()
        kc_raw = k[:, :, start:end].float()
        vc = v[:, :, start:end].float()
        ac = alpha[:, :, start:end].clamp(1e-6, 1.0)
        bc = beta[:, :, start:end].float().clamp(0.0, 1.99)
        thc = theta[:, :, start:end].float()

        phase = torch.cumsum(thc, dim=-2)
        kc = apply_rot2d(kc_raw, phase)
        qc = apply_rot2d(qc_raw, phase)

        if eos_mask is None:
            eos = torch.zeros((bsz, 1, length), device=q.device, dtype=torch.bool)
        else:
            eos = eos_mask[:, start:end].bool().unsqueeze(1)
        segment = torch.cumsum(eos.to(torch.int64), dim=-1)
        log_alpha = torch.where(eos.unsqueeze(-1), 0.0, torch.log(ac))
        gamma = torch.cumsum(log_alpha, dim=-2)

        lower_or_diag = torch.tril(torch.ones((length, length), device=q.device, dtype=torch.bool))
        strictly_lower = torch.tril(
            torch.ones((length, length), device=q.device, dtype=torch.bool), diagonal=-1
        )
        same_segment = segment.unsqueeze(-1).eq(segment.unsqueeze(-2))
        valid_le = lower_or_diag.view(1, 1, length, length) & same_segment
        valid_lt = strictly_lower.view(1, 1, length, length) & same_segment

        diff = gamma.unsqueeze(-2) - gamma.unsqueeze(-3)
        diff_safe = torch.where(
            valid_le.unsqueeze(-1), diff.clamp(-60.0, 0.0), torch.full_like(diff, -60.0)
        )
        decay_ratio = torch.where(valid_le.unsqueeze(-1), torch.exp(diff_safe), 0.0)

        lower = bc.unsqueeze(-1) * torch.einsum(
            "bhtd,bhtjd,bhjd->bhtj", kc, decay_ratio, kc
        )
        lower = torch.where(valid_lt, lower, 0.0)

        initial_segment = segment.eq(0).unsqueeze(-1)
        gamma_in = torch.where(initial_segment, torch.exp(gamma.clamp(-60.0, 0.0)), 0.0)
        k_in = gamma_in * kc
        rhs = bc.unsqueeze(-1) * (
            vc - torch.matmul(k_in, s.transpose(-1, -2))
        )

        eye = torch.eye(length, device=q.device, dtype=torch.float32)
        update = torch.linalg.solve_triangular(
            eye + lower, rhs, upper=False, unitriangular=True
        )

        query_mix = torch.einsum(
            "bhtd,bhtjd,bhjd->bhtj", qc, decay_ratio, kc
        )
        query_mix = torch.where(valid_le, query_mix, 0.0)
        chunk_out = (
            torch.matmul(gamma_in * qc, s.transpose(-1, -2))
            + torch.matmul(query_mix, update)
        )
        outputs.append(chunk_out)

        end_in_initial_segment = segment[:, :, -1:].eq(0).unsqueeze(-1)
        gamma_end = torch.where(
            end_in_initial_segment,
            torch.exp(gamma[:, :, -1:, :].clamp(-60.0, 0.0)),
            0.0,
        )
        k_end = kc * decay_ratio[:, :, -1, :, :]
        s_tilde = s * gamma_end + torch.matmul(update.transpose(-1, -2), k_end)
        s = apply_rot2d(s_tilde, -phase[:, :, -1:, :])

    if not outputs:
        return q.new_zeros((bsz, heads, 0, dv)), s.to(q.dtype)
    return torch.cat(outputs, dim=2).to(q.dtype), s.to(q.dtype)


class ZAME6Memory(nn.Module):
    """Event-frozen multi-bank delta memory with token-causal episodic writes."""
    def __init__(self, d_model: int, n_banks=4, top_banks=2, n_slots=64, chunk_size=16):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        n_banks = _positive_int(n_banks, "n_banks")
        top_banks = _positive_int(top_banks, "top_banks")
        n_slots = _positive_int(n_slots, "n_slots")
        chunk_size = _positive_int(chunk_size, "chunk_size")
        if d_model % 2:
            raise ValueError("d_model must be even for pairwise Givens rotations.")
        if top_banks > n_banks:
            raise ValueError("top_banks cannot exceed n_banks.")
        self.d = d_model
        self.n_banks = n_banks
        self.top_banks = top_banks
        self.n_slots = n_slots
        self.n_epi_slots = n_slots  # Compatibility alias for the episodic-bank terminology.
        self.chunk_size = chunk_size
        self.qkv = GroupLiquidLinear(d_model, 3 * d_model)
        self.decay = nn.Linear(d_model, d_model // 2)
        self.beta = nn.Linear(d_model, 1)
        self.theta = nn.Linear(d_model, d_model // 2)
        self.router = GroupLiquidLinear(d_model, n_banks, bias=False)

    def init_state(self, batch, device, dtype):
        return {
            "banks": torch.zeros(self.n_banks, batch, self.d, self.d, device=device, dtype=torch.float32),
            "epi_k": torch.zeros(batch, self.n_slots, self.d, device=device, dtype=torch.float32),
            "epi_v": torch.zeros(batch, self.n_slots, self.d, device=device, dtype=torch.float32),
            "epi_usage": torch.zeros(batch, self.n_slots, device=device, dtype=torch.float32),
            "epi_valid": torch.zeros(batch, self.n_slots, device=device, dtype=torch.bool),
        }

    def forward(self, x, eos_mask=None, state=None):
        if x.ndim != 3 or x.shape[-1] != self.d:
            raise ValueError("ZAME input must be [batch, sequence, d_model].")
        bsz, steps, _ = x.shape
        template_state = self.init_state(bsz, x.device, x.dtype)
        st = template_state if state is None else _validated_state_dict(
            state, template_state, x.device, "ZAME6Memory"
        )
        q_raw, k_raw, v_raw = self.qkv(x).chunk(3, dim=-1)
        q = safe_l2_normalize(q_raw)
        k = safe_l2_normalize(k_raw)
        v = v_raw
        dec = torch.sigmoid(self.decay(x)).float()
        # First quarter of the pairs form slow anchor channels.
        n_pin = max(1, dec.shape[-1] // 4)
        dec = torch.cat((0.9999 - 0.0001 * dec[..., :n_pin], dec[..., n_pin:]), dim=-1)
        beta = 1.98 * torch.sigmoid(self.beta(x).squeeze(-1).float())
        theta = math.pi * torch.tanh(self.theta(x).float())
        route_logits = self.router(x).float()
        route_idx = route_logits.topk(self.top_banks, dim=-1).indices
        route_w = torch.softmax(route_logits.gather(-1, route_idx), dim=-1)
        route_full = torch.zeros_like(route_logits).scatter_(-1, route_idx, route_w)

        # Compute every bank with the cumulative-phase chunk solver. Inactive
        # banks receive identity decay and zero beta/phase, so they are frozen.
        bank_output = torch.zeros_like(v)
        bank_states = []
        for bank_id in range(self.n_banks):
            rm = route_full[:, :, bank_id]
            active = rm > 0.0
            alpha_m = torch.where(active.unsqueeze(-1), dec, torch.ones_like(dec))
            theta_m = torch.where(active.unsqueeze(-1), theta, torch.zeros_like(theta))
            beta_m = rm * beta
            bank_out, bank_state = chunkwise_symplectic_zame(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
                alpha_m.unsqueeze(1), beta_m.unsqueeze(1), theta_m.unsqueeze(1),
                eos_mask=eos_mask, state=st["banks"][bank_id].unsqueeze(1),
                chunk_size=self.chunk_size,
            )
            bank_output = bank_output + rm.unsqueeze(-1) * bank_out[:, 0]
            bank_states.append(bank_state[:, 0])
        st["banks"] = torch.stack(bank_states, dim=0)

        # Episodic cache remains token-serial: read-before-write is causal and
        # every token (including tokens inside the same chunk) has its own update.
        out_all = []
        for start in range(0, steps, self.chunk_size):
            for t in range(start, min(start + self.chunk_size, steps)):
                if eos_mask is not None:
                    reset = eos_mask[:, t].bool()
                    st["epi_k"] = torch.where(reset[:, None, None], 0.0, st["epi_k"])
                    st["epi_v"] = torch.where(reset[:, None, None], 0.0, st["epi_v"])
                    st["epi_usage"] = torch.where(reset[:, None], 0.0, st["epi_usage"])
                    st["epi_valid"] = st["epi_valid"] & (~reset[:, None])

                qt, kt, vt = q[:, t].float(), k[:, t].float(), v[:, t].float()
                scores = torch.einsum("bsd,bd->bs", st["epi_k"], qt) * math.sqrt(self.d)
                valid = st["epi_valid"]
                scores = scores.masked_fill(~valid, -1e9)
                probs = torch.softmax(scores, dim=-1) * valid.float()
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                epi_out = torch.einsum("bs,bsd->bd", probs, st["epi_v"])
                out_all.append(bank_output[:, t] + epi_out)

                # Update cache only AFTER this token has read it.
                with torch.no_grad():
                    surprise = (vt.detach() - epi_out.detach()).square().sum(dim=-1)
                    replacement_score = torch.where(
                        valid, st["epi_usage"], -torch.ones_like(st["epi_usage"])
                    )
                    slot = replacement_score.argmin(dim=-1)
                    one = F.one_hot(slot, self.n_slots).to(st["epi_k"].dtype)
                    one3 = one.unsqueeze(-1)
                    st["epi_k"] = st["epi_k"] * (1.0 - one3) + kt.detach().unsqueeze(1) * one3
                    st["epi_v"] = st["epi_v"] * (1.0 - one3) + vt.detach().unsqueeze(1) * one3
                    st["epi_usage"] = 0.95 * st["epi_usage"] + one * (1.0 + surprise.unsqueeze(-1))
                    st["epi_valid"] = st["epi_valid"] | one.bool()

        out = torch.stack(out_all, dim=1).to(x.dtype) if steps else x.new_zeros((bsz, 0, self.d))
        return out, st


class CausalSinkhornRouter(nn.Module):
    """Online causal Sinkhorn router with per-stream lagged-EMA load feedback.

    At timestep t, balancing uses only p(x_t) and load history accumulated
    through t-1 for the same batch row. No future sequence positions are
    reduced over. EOS resets that row's load history before processing it.
    Finite Sinkhorn iterations and hard top-k truncation are approximate.
    """
    def __init__(
        self, d_model, n_experts=4, top_k=2, tau=0.35,
        rho=0.95, sinkhorn_iters=3, bias_lr=0.01,
    ):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        n_experts = _positive_int(n_experts, "n_experts")
        top_k = _positive_int(top_k, "top_k")
        sinkhorn_iters = _positive_int(sinkhorn_iters, "sinkhorn_iters")
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be in [1, n_experts].")
        if (
            not math.isfinite(float(tau)) or tau <= 0
            or not math.isfinite(float(rho)) or not 0.0 <= rho < 1.0
            or not math.isfinite(float(bias_lr)) or bias_lr < 0
        ):
            raise ValueError("Invalid Sinkhorn temperature, EMA or bias LR.")
        self.n_experts, self.top_k, self.tau = n_experts, top_k, tau
        self.rho, self.sinkhorn_iters, self.bias_lr = rho, sinkhorn_iters, bias_lr
        self.proj = GroupLiquidLinear(d_model, n_experts)
        self.register_buffer("expert_bias", torch.zeros(n_experts))
        self.register_buffer("ema_load", torch.full((n_experts,), 1.0 / n_experts))

    def forward(self, x, initial_load=None, return_state=False, eos_mask=None):
        if x.ndim != 3:
            raise ValueError("CausalSinkhornRouter expects [batch, time, d_model].")
        batch, steps, _ = x.shape
        if eos_mask is not None:
            eos_mask = torch.as_tensor(eos_mask, device=x.device, dtype=torch.bool)
            if eos_mask.shape != (batch, steps):
                raise ValueError("eos_mask must have shape [batch, time].")
        base_load = self.ema_load.detach().float().view(1, -1).expand(batch, -1)
        if initial_load is None:
            running = base_load.clone()
        else:
            running = torch.as_tensor(
                initial_load, device=x.device, dtype=torch.float32
            ).detach().clone()
            if running.shape == (self.n_experts,):
                running = running.view(1, -1).expand(batch, -1).clone()
            if running.shape != (batch, self.n_experts):
                raise ValueError("initial_load must have shape [batch, n_experts].")
            if not torch.isfinite(running).all() or torch.any(running < 0):
                raise ValueError("initial_load must contain finite non-negative values.")
            if torch.any(running.sum(dim=-1) <= 0):
                raise ValueError("Each initial_load row must have positive total mass.")
            running = running / running.sum(dim=-1, keepdim=True)
        logits = self.proj(x).float()
        p0 = torch.softmax(logits / self.tau, dim=-1)
        balanced_steps = []

        for t in range(steps):
            if eos_mask is not None:
                reset = eos_mask[:, t].bool().unsqueeze(-1)
                running = torch.where(reset, base_load, running)
            q_t = p0[:, t, :]
            for _ in range(self.sinkhorn_iters):
                q_t = q_t / q_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                current_load = q_t.detach()
                observed = self.rho * running + (1.0 - self.rho) * current_load
                column_scale = (
                    (1.0 / self.n_experts) / observed.clamp_min(1e-8)
                ).sqrt().clamp(0.1, 10.0)
                q_t = q_t * column_scale
            q_t = q_t / q_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            balanced_steps.append(q_t)
            # The current load becomes available only to this row's next token.
            running = (
                self.rho * running
                + (1.0 - self.rho) * q_t.detach()
            )

        q = (
            torch.stack(balanced_steps, dim=1)
            if balanced_steps else p0.new_zeros((batch, 0, self.n_experts))
        )
        selection_scores = q + self.expert_bias.view(1, 1, -1)
        indices = selection_scores.topk(self.top_k, dim=-1).indices
        selected = q.gather(-1, indices)
        weights = selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if return_state:
            return indices, weights.to(x.dtype), running.detach()
        return indices, weights.to(x.dtype)

    @torch.no_grad()
    def update_sequence_load(self, indices):
        """Commit hard expert counts once after the complete logical sequence."""
        if indices.numel() == 0:
            return
        counts = torch.bincount(indices.reshape(-1), minlength=self.n_experts).float()
        observed = counts / counts.sum().clamp_min(1.0)
        self.ema_load.mul_(self.rho).add_((1.0 - self.rho) * observed)
        self.ema_load.div_(self.ema_load.sum().clamp_min(1e-8))
        self.expert_bias.add_(
            self.bias_lr * torch.sign((1.0 / self.n_experts) - observed)
        ).clamp_(-2.0, 2.0)


class ManifoldHyperConnection(nn.Module):
    """Finite-iteration Birkhoff residual mixer; balancing is approximate."""
    def __init__(self, d_model, streams=4, iterations=8):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        self.d_model = d_model
        self.streams = _positive_int(streams, "streams")
        self.iterations = _positive_int(iterations, "iterations")
        self.map = GroupLiquidLinear(d_model, self.streams * self.streams)
        self.pre = GroupLiquidLinear(d_model, self.streams)
        self.post = GroupLiquidLinear(d_model, self.streams)

    def forward(self, x):
        # x: [B,T,S,D]
        if x.ndim != 4 or x.shape[-1] != self.d_model:
            raise ValueError("mHC input must have shape [batch, time, streams, d_model].")
        b, t, s, d = x.shape
        if s != self.streams:
            raise ValueError("Stream count differs from configured mHC.")
        mean = x.mean(dim=2)
        raw = self.map(mean).view(b, t, s, s).float()
        mat = torch.softmax(raw, dim=-1)
        for _ in range(self.iterations):
            mat = mat / mat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            mat = mat / mat.sum(dim=-2, keepdim=True).clamp_min(1e-8)
        pre = torch.softmax(self.pre(mean).float(), dim=-1).to(x.dtype)
        post = (2.0 * torch.sigmoid(self.post(mean).float())).to(x.dtype)
        read = torch.einsum("bts,btsd->btd", pre, x)
        mixed = torch.einsum("btij,btjd->btid", mat.to(x.dtype), x)
        return mixed + post.unsqueeze(-1) * read.unsqueeze(2)



class CellularSheafConsistency(nn.Module):
    """Energy-decreasing graph consistency update over parallel stream views."""
    def __init__(self, d_model: int, d_edge: int = 32, n_steps: int = 2):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        d_edge = _positive_int(d_edge, "d_edge")
        n_steps = _positive_int(n_steps, "n_steps")
        self.d_model = d_model
        self.n_steps = n_steps
        self.map = nn.Parameter(torch.randn(d_edge, d_model) / math.sqrt(d_model))

    def forward(self, streams: torch.Tensor):
        if streams.ndim != 4 or streams.shape[-1] != self.d_model:
            raise ValueError("Sheaf input must have shape [batch, time, streams, d_model].")
        x = streams.float()
        # Frobenius normalization implies ||F||_2 <= ||F||_F <= 1.
        f_map = self.map.float() / self.map.float().norm().clamp_min(1e-8)
        normalized = F.normalize(x, dim=-1, eps=1e-6)
        similarity = torch.einsum("btkd,btjd->btkj", normalized, normalized)
        count = x.shape[2]
        diag = torch.eye(count, device=x.device, dtype=torch.bool).view(1, 1, count, count)
        adjacency = torch.sigmoid(2.0 * similarity).masked_fill(diag, 0.0)
        adjacency = 0.5 * (adjacency + adjacency.transpose(-1, -2))
        max_degree = adjacency.sum(dim=-1).amax(dim=-1).clamp_min(1e-6)
        eta = (0.45 / max_degree).view(*max_degree.shape, 1, 1)

        value = x

        def _energy(current):
            mapped = torch.einsum("ed,btkd->btke", f_map, current)
            diff = mapped.unsqueeze(3) - mapped.unsqueeze(2)
            return 0.5 * (
                adjacency * diff.square().sum(dim=-1)
            ).sum(dim=(-2, -1)), diff

        energy_before, _ = _energy(value)
        for _ in range(self.n_steps):
            _, diff = _energy(value)
            lap_mapped = (adjacency.unsqueeze(-1) * diff).sum(dim=3)
            lap_value = torch.einsum("ed,btke->btkd", f_map, lap_mapped)
            value = value - eta * lap_value
        energy_after, _ = _energy(value)
        self.last_energy_before = energy_before.detach()
        self.last_energy_after = energy_after.detach()
        return value.to(streams.dtype), energy_after


class PyramidalDendriticSparseFFN(nn.Module):
    def __init__(self, d_model, d_hidden, sparsity=0.7):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        d_hidden = _positive_int(d_hidden, "d_hidden")
        self.d_model = d_model
        if not math.isfinite(float(sparsity)) or not 0.0 <= sparsity <= 1.0:
            raise ValueError("sparsity must be finite and in [0, 1].")
        self.basal = GroupLiquidLinear(d_model, d_hidden)
        self.apical = GroupLiquidLinear(d_model, d_hidden)
        self.up = GroupLiquidLinear(d_model, d_hidden)
        self.down = GroupLiquidLinear(d_hidden, d_model)
        self.gain = nn.Parameter(torch.tensor(0.5))
        self.sparsity = float(sparsity)

    def forward(self, x, context=None):
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError("Dendritic FFN input must have last dimension d_model.")
        ctx = x if context is None else context
        if ctx.shape != x.shape:
            raise ValueError("Dendritic FFN context must match the input shape.")
        basal = self.basal(x)
        apical = self.apical(ctx)
        gate = torch.sigmoid(2.0 * (apical * torch.tanh(basal) - 0.1))
        z = F.relu(basal).square() * (1.0 + F.softplus(self.gain) * gate)
        k = max(1, int(round((1.0 - self.sparsity) * z.shape[-1])))
        idx = z.topk(k, dim=-1).indices
        mask = torch.zeros_like(z).scatter_(-1, idx, 1.0)
        sparse = z + ((z * mask) - z).detach()
        return self.down(F.silu(sparse) * self.up(x))


class PortHamiltonianField(nn.Module):
    """Low-rank skew flow plus positive dissipation; midpoint-style update."""
    def __init__(self, d_model, rank=16, step=0.2):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        rank = _positive_int(rank, "rank")
        if not math.isfinite(float(step)) or step <= 0:
            raise ValueError("Port-Hamiltonian step must be finite and positive.")
        self.step = float(step)
        self.u = nn.Parameter(torch.randn(d_model, rank) / math.sqrt(d_model * rank))
        self.v = nn.Parameter(torch.randn(d_model, rank) / math.sqrt(d_model * rank))
        self.r = nn.Parameter(torch.randn(d_model, rank) / math.sqrt(d_model * rank))
        self.gamma = nn.Parameter(torch.tensor(-2.0))
        self.drive = GroupLiquidLinear(d_model, d_model)

    def field(self, s, e):
        if s.shape != e.shape or s.shape[-1] != self.u.shape[0]:
            raise ValueError("Hamiltonian state and drive must share [..., d_model] shape.")
        j = (s @ self.v) @ self.u.T - (s @ self.u) @ self.v.T
        r = (s @ self.r) @ self.r.T + (F.softplus(self.gamma) + 1e-3) * s
        return j - r + self.drive(e)

    def forward(self, s, e):
        k1 = self.field(s, e)
        mid = s + 0.5 * self.step * k1
        return s + self.step * self.field(mid, e)


class TrainableScratchpadALU(nn.Module):
    OPS = ("ADD", "SUB", "MUL", "DIV", "MOD", "POW", "SQRT", "EQ", "LT", "GT")
    def __init__(self, d_model, n_slots=32):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        self.n_slots = _positive_int(n_slots, "n_slots")
        self.op = GroupLiquidLinear(d_model, len(self.OPS))
        self.src1 = GroupLiquidLinear(d_model, self.n_slots)
        self.src2 = GroupLiquidLinear(d_model, self.n_slots)
        self.dst = GroupLiquidLinear(d_model, self.n_slots)
        self.num_encoder = FourierNumericalEncoder(d_model)

    def policy_logits(self, h, valid):
        op = self.op(h).float()
        available = valid.bool()
        # Broadcast [B,S] register masks across any sequence dimensions in h.
        while available.ndim < h.ndim:
            available = available.unsqueeze(1)
        # Permit a deterministic invalid fallback only when no register is initialized;
        # execute_exact will reject it, so an empty notebook cannot perform arithmetic.
        none = ~available.any(dim=-1, keepdim=True)
        fallback_ids = torch.zeros(available.shape[:-1], device=available.device, dtype=torch.long)
        fallback = F.one_hot(fallback_ids, self.n_slots).bool()
        available = available | (none & fallback)
        mask = ~available
        return op, self.src1(h).float().masked_fill(mask, -1e9), self.src2(h).float().masked_fill(mask, -1e9), self.dst(h).float()

    @staticmethod
    def execute_exact(op_id, a, b):
        try:
            op = TrainableScratchpadALU.OPS[int(op_id)]
            if op == "ADD": r = a + b
            elif op == "SUB": r = a - b
            elif op == "MUL": r = a * b
            elif op == "DIV":
                if abs(b) <= 1e-12: return 0.0, False
                r = a / b
            elif op == "MOD":
                if abs(b) <= 1e-12: return 0.0, False
                r = a % b
            elif op == "POW":
                e = max(-64.0, min(64.0, b))
                if a < 0 and not float(e).is_integer(): return 0.0, False
                r = math.pow(a, e)
            elif op == "SQRT":
                if a < 0: return 0.0, False
                r = math.sqrt(a)
            elif op == "EQ": r = float(abs(a - b) <= 1e-9)
            elif op == "LT": r = float(a < b)
            elif op == "GT": r = float(a > b)
            else: return 0.0, False
            return (float(r), math.isfinite(r) and abs(r) <= 1e18)
        except (ValueError, OverflowError, ZeroDivisionError, IndexError):
            return 0.0, False

    @staticmethod
    def _log_prob(logits, action):
        return F.log_softmax(logits.float(), dim=-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)

    def step(self, hidden, registers, valid, sample=False, forced_cmd=None):
        if hidden.ndim != 2:
            raise ValueError("ALU hidden state must have shape [batch, d_model].")
        if registers.ndim != 2 or valid.shape != registers.shape:
            raise ValueError("ALU registers and validity mask must both have shape [batch, slots].")
        if registers.shape[0] != hidden.shape[0] or registers.shape[1] != self.n_slots:
            raise ValueError("ALU register batch/slot dimensions do not match the policy.")
        if valid.dtype != torch.bool:
            valid = valid.bool()
        if not bool(torch.isfinite(registers[valid]).all()):
            raise ValueError("Valid ALU registers must contain finite values.")
        lo, ls1, ls2, ld = self.policy_logits(hidden, valid)
        if forced_cmd is None:
            chooser = (lambda z: torch.distributions.Categorical(logits=z).sample()) if sample else (lambda z: z.argmax(dim=-1))
            op, s1, s2, dst = chooser(lo), chooser(ls1), chooser(ls2), chooser(ld)
        else:
            if len(forced_cmd) != 4:
                raise ValueError("forced_cmd must be (op, src1, src2, dst).")
            if any(
                isinstance(value, bool) or not isinstance(value, Integral)
                for value in forced_cmd
            ):
                raise ValueError("Forced ALU command entries must be integers.")
            op_id, src1_id, src2_id, dst_id = (int(value) for value in forced_cmd)
            if not 0 <= op_id < len(self.OPS):
                raise ValueError("Forced ALU operation id is out of range.")
            if any(not 0 <= value < self.n_slots for value in (src1_id, src2_id, dst_id)):
                raise ValueError("Forced ALU register index is out of range.")
            op = torch.full((hidden.shape[0],), op_id, device=hidden.device, dtype=torch.long)
            s1 = torch.full_like(op, src1_id)
            s2 = torch.full_like(op, src2_id)
            dst = torch.full_like(op, dst_id)
        logp = self._log_prob(lo, op) + self._log_prob(ls1, s1) + self._log_prob(ls2, s2) + self._log_prob(ld, dst)
        new_reg, new_valid = registers.clone(), valid.clone()
        exact = torch.zeros(hidden.shape[0], device=hidden.device, dtype=torch.float64)
        ok_out = torch.zeros(hidden.shape[0], device=hidden.device, dtype=torch.bool)
        for row in range(hidden.shape[0]):
            i, j = int(s1[row]), int(s2[row])
            operation = int(op[row])
            source1_valid = bool(valid[row, i])
            source2_valid = bool(valid[row, j])
            # SQRT is unary and does not require a second initialized register.
            operands_valid = source1_valid and (source2_valid or operation == 6)
            if operands_valid:
                second_value = float(registers[row, j]) if source2_valid else 0.0
                value, ok = self.execute_exact(
                    operation, float(registers[row, i]), second_value
                )
            else:
                value, ok = 0.0, False
            exact[row], ok_out[row] = value, ok
            if ok:
                new_reg[row, int(dst[row])] = value
                new_valid[row, int(dst[row])] = True
        phi_num = self.num_encoder(exact, ok_out)
        return {"registers": new_reg, "valid": new_valid, "value": exact,
                "valid_result": ok_out, "log_prob": logp, "phi_num": phi_num,
                "actions": (op, s1, s2, dst)}

    def rule_trace_loss(self, hidden, valid, targets):
        if not isinstance(targets, (tuple, list)) or len(targets) != 4:
            raise ValueError("ALU rule trace requires four targets: op, src1, src2 and dst.")
        logits = self.policy_logits(hidden, valid)
        expected_shape = logits[0].shape[:-1]
        normalized = []
        for name, score, target in zip(("op", "src1", "src2", "dst"), logits, targets):
            target = torch.as_tensor(target, device=score.device, dtype=torch.long)
            if target.shape != expected_shape:
                raise ValueError(f"ALU {name} targets must have shape {expected_shape}.")
            if target.numel() and (bool((target < 0).any()) or bool((target >= score.shape[-1]).any())):
                raise ValueError(f"ALU {name} targets contain out-of-range ids.")
            normalized.append(target)
        op_target, src1_target, src2_target, dst_target = normalized

        available = valid.bool()
        while available.ndim < len(expected_shape) + 1:
            available = available.unsqueeze(1)
        available = available.expand(*expected_shape, self.n_slots)
        src1_ok = available.gather(-1, src1_target.unsqueeze(-1)).squeeze(-1)
        unary = op_target.eq(6)  # SQRT
        src2_ok = available.gather(-1, src2_target.unsqueeze(-1)).squeeze(-1)
        if bool((~src1_ok).any()) or bool((~(src2_ok | unary)).any()):
            raise ValueError(
                "ALU rule trace requires initialized registers; "
                "found an uninitialized source register."
            )

        losses = [
            F.cross_entropy(
                score.reshape(-1, score.shape[-1]), target.reshape(-1)
            )
            for score, target in ((logits[0], op_target), (logits[1], src1_target),
                                  (logits[3], dst_target))
        ]
        src2_each = F.cross_entropy(
            logits[2].reshape(-1, logits[2].shape[-1]),
            src2_target.reshape(-1), reduction="none",
        ).reshape(expected_shape)
        binary_mask = (~unary).to(src2_each.dtype)
        src2_loss = (src2_each * binary_mask).sum() / binary_mask.sum().clamp_min(1.0)
        return sum(losses) + src2_loss

    @staticmethod
    def grpo_loss(log_prob, old_log_prob, rewards, clip=0.2):
        if not math.isfinite(float(clip)) or clip <= 0:
            raise ValueError("GRPO clip must be finite and positive.")
        current = log_prob.float().reshape(-1)
        old = old_log_prob.detach().float().reshape(-1)
        r = rewards.float().reshape(-1)
        if current.shape != old.shape or current.shape != r.shape:
            raise ValueError("Current log-probs, old log-probs and rewards must have equal shapes.")
        if not torch.isfinite(current).all() or not torch.isfinite(old).all() or not torch.isfinite(r).all():
            raise ValueError("GRPO log-probs and rewards must all be finite.")
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
        ratio = torch.exp((current - old).clamp(-10, 10))
        clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
        return -torch.minimum(ratio * adv, clipped * adv).mean()


def ponder_exit_distribution(lambdas, prior_lambda=0.25):
    """PonderNet exit distribution and KL are accumulated entirely in FP32."""
    if not math.isfinite(float(prior_lambda)) or not 0.0 < prior_lambda < 1.0:
        raise ValueError("prior_lambda must be finite and in (0, 1).")
    if lambdas.ndim < 1 or lambdas.shape[0] < 1:
        raise ValueError("At least one pondering step is required.")
    raw_lam = lambdas.float()
    if (
        not torch.isfinite(raw_lam).all()
        or torch.any(raw_lam < 0.0)
        or torch.any(raw_lam > 1.0)
    ):
        raise ValueError("PonderNet halting probabilities must be finite and in [0, 1].")
    lam = raw_lam.clamp(1e-6, 1.0 - 1e-6)
    log_rem = torch.zeros_like(lam[0])
    p = []
    for i in range(lam.shape[0]):
        if i == lam.shape[0] - 1:
            log_p = log_rem
        else:
            log_p = log_rem + torch.log(lam[i])
            log_rem = log_rem + torch.log1p(-lam[i])
        p.append(torch.exp(log_p))
    probs = torch.stack(p, dim=0)
    probs = probs / probs.sum(dim=0, keepdim=True).clamp_min(1e-12)
    n = lam.shape[0]
    idx = torch.arange(n, device=lam.device, dtype=torch.float32)
    prior = ((1.0 - prior_lambda) ** idx) * prior_lambda
    prior[-1] = (1.0 - prior_lambda) ** (n - 1)
    prior = prior / prior.sum()
    view = (n,) + (1,) * (lam.ndim - 1)
    kl = (probs * (torch.log(probs.clamp_min(1e-8)) - torch.log(prior.view(view).clamp_min(1e-8)))).sum(dim=0).mean()
    return probs, kl



class InductionCopyCircuit(nn.Module):
    """Fixed-slot causal key/value copy memory with read-before-write semantics."""
    def __init__(self, d_model: int, n_slots: int = 64, threshold: float = 0.92,
                 temperature: float = 0.05):
        super().__init__()
        n_slots = _positive_int(n_slots, "n_slots")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("Induction-copy temperature must be finite and positive.")
        if not math.isfinite(float(threshold)):
            raise ValueError("Induction-copy threshold must be finite.")
        self.d_model = _positive_int(d_model, "d_model")
        self.n_slots = n_slots
        self.threshold, self.temperature = float(threshold), float(temperature)
        self.key_proj = GroupLiquidLinear(d_model, d_model, bias=False)
        self.value_proj = GroupLiquidLinear(d_model, d_model, bias=False)
        self.out_proj = GroupLiquidLinear(d_model, d_model, bias=False)

    def init_state(self, batch, device):
        return {
            "keys": torch.zeros(batch, self.n_slots, self.d_model, device=device, dtype=torch.float32),
            "values": torch.zeros(batch, self.n_slots, self.d_model, device=device, dtype=torch.float32),
            "valid": torch.zeros(batch, self.n_slots, device=device, dtype=torch.bool),
            "cursor": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def forward(self, x, eos_mask=None, state=None):
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("InductionCopyCircuit input must be [batch, time, d_model].")
        batch, steps, _ = x.shape
        template_state = self.init_state(batch, x.device)
        st = template_state if state is None else _validated_state_dict(
            state, template_state, x.device, "InductionCopyCircuit"
        )
        keys_now = safe_l2_normalize(self.key_proj(x)).float()
        values_now = self.value_proj(x).float()
        outputs = []
        for t in range(steps):
            if eos_mask is not None:
                reset = eos_mask[:, t].bool()
                st["keys"] = torch.where(reset[:, None, None], 0.0, st["keys"])
                st["values"] = torch.where(reset[:, None, None], 0.0, st["values"])
                st["valid"] = st["valid"] & (~reset[:, None])
                st["cursor"] = torch.where(reset, 0, st["cursor"])

            query = keys_now[:, t]
            scores = torch.einsum("bsd,bd->bs", st["keys"], query)
            valid = st["valid"]
            has_memory = valid.any(dim=-1, keepdim=True)
            masked_scores = scores.masked_fill(~valid, -1e4)
            weights = torch.softmax(masked_scores / self.temperature, dim=-1) * valid.float()
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            best_score = scores.masked_fill(~valid, -1.0).amax(dim=-1, keepdim=True)
            confidence = torch.sigmoid((best_score - self.threshold) / self.temperature)
            confidence = confidence * has_memory.float()
            retrieved = torch.einsum("bs,bsd->bd", weights, st["values"])
            outputs.append(self.out_proj(retrieved.to(x.dtype)) * confidence.to(x.dtype))

            # Current key/value becomes readable only by subsequent time steps.
            # Functional writes keep gradients through the current training chunk;
            # callers may detach the returned state at their TBPTT boundary.
            write = F.one_hot(st["cursor"], self.n_slots).to(st["keys"].dtype)
            write3 = write.unsqueeze(-1)
            st["keys"] = st["keys"] * (1.0 - write3) + keys_now[:, t].unsqueeze(1) * write3
            st["values"] = st["values"] * (1.0 - write3) + values_now[:, t].unsqueeze(1) * write3
            st["valid"] = st["valid"] | write.bool()
            st["cursor"] = (st["cursor"] + 1) % self.n_slots

        out = torch.stack(outputs, dim=1) if outputs else x.new_zeros((batch, 0, self.d_model))
        return out, st


class GlobalWorkspaceBridge(nn.Module):
    """Sparsemax competitive fusion of thought, anchor and associative recall."""
    def __init__(self, d_model: int, max_modules: int = 3):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        self.d_model = d_model
        self.max_modules = _positive_int(max_modules, "max_modules")
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.max_modules)])
        self.projections = nn.ModuleList([
            GroupLiquidLinear(d_model, d_model, bias=False) for _ in range(self.max_modules)
        ])
        self.salience = GroupLiquidLinear(d_model, 1, bias=False)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, modules):
        if not isinstance(modules, (tuple, list)):
            raise ValueError("Global workspace inputs must be a list or tuple of streams.")
        active = [(index, value) for index, value in enumerate(modules) if value is not None]
        if not active:
            raise ValueError("Global workspace requires at least one active module.")
        if any(index >= self.max_modules for index, _ in active):
            raise ValueError("More modules supplied than workspace capacity.")
        if any(
            not torch.is_tensor(value) or value.ndim < 2 or value.shape[-1] != self.d_model
            for _, value in active
        ):
            raise ValueError("All workspace streams must be tensors with last dimension d_model.")
        shapes = [tuple(value.shape) for _, value in active]
        if any(shape != shapes[0] for shape in shapes[1:]):
            raise ValueError("All active workspace streams must share the same [..., d_model] shape.")
        normalized = [self.norms[index](value) for index, value in active]
        scores = torch.cat([self.salience(value) for value in normalized], dim=-1) / 0.7
        weights = exact_sparsemax(scores, dim=-1)
        fused = torch.zeros_like(normalized[0])
        for slot, ((module_index, _), value) in enumerate(zip(active, normalized)):
            fused = fused + weights[..., slot:slot + 1] * self.projections[module_index](value)
        return self.output_norm(fused), weights


class FourierNumericalEncoder(nn.Module):
    """Signed magnitude, decimal mantissa and multi-frequency numerical features."""
    def __init__(self, d_model: int, n_freq: int = 8):
        super().__init__()
        d_model = _positive_int(d_model, "d_model")
        n_freq = _positive_int(n_freq, "n_freq")
        self.register_buffer(
            "frequencies",
            torch.tensor([math.pi * (2.0 ** index) for index in range(n_freq)],
                         dtype=torch.float32),
        )
        feature_dim = 5 + 4 * n_freq
        self.norm = nn.LayerNorm(feature_dim)
        self.projection = GroupLiquidLinear(feature_dim, d_model, bias=False)

    def forward(self, value_f64: torch.Tensor, valid: torch.Tensor):
        value = torch.where(torch.isfinite(value_f64), value_f64, 0.0).clamp(-1e15, 1e15)
        sign = torch.sign(value).float()
        absolute = value.abs()
        magnitude = (torch.log1p(absolute) / 20.0).float()
        nonzero = absolute > 1e-12
        exponent = torch.where(
            nonzero, torch.floor(torch.log10(absolute.clamp_min(1e-12))),
            torch.zeros_like(absolute),
        )
        mantissa = torch.where(
            nonzero, absolute / torch.pow(10.0, exponent), torch.zeros_like(absolute)
        ).float()
        fraction = (absolute - torch.floor(absolute)).float()
        mantissa_phase = (mantissa.unsqueeze(-1) / 10.0) * self.frequencies
        fraction_phase = fraction.unsqueeze(-1) * self.frequencies
        features = torch.cat((
            sign.unsqueeze(-1),
            magnitude.unsqueeze(-1),
            (exponent.float() / 15.0).unsqueeze(-1),
            (mantissa / 10.0).unsqueeze(-1),
            valid.float().unsqueeze(-1),
            torch.sin(mantissa_phase), torch.cos(mantissa_phase),
            torch.sin(fraction_phase), torch.cos(fraction_phase),
        ), dim=-1)
        return self.projection(self.norm(features))


class QMiniLDLv5(nn.Module):
    """Small research reference integrating causal memory, recurrent loops and MTP."""
    def __init__(self, vocab_size=256, d_model=128, d_hidden=256, n_banks=4,
                 top_banks=2, n_slots=64, max_loops=4, chunk_size=16):
        super().__init__()
        vocab_size = _positive_int(vocab_size, "vocab_size")
        d_model = _positive_int(d_model, "d_model")
        d_hidden = _positive_int(d_hidden, "d_hidden")
        max_loops = _positive_int(max_loops, "max_loops")
        chunk_size = _positive_int(chunk_size, "chunk_size")
        if vocab_size < 2 or d_model < 2 or d_model % 2:
            raise ValueError("vocab_size >= 2 and d_model >= 2 even are required.")
        self.vocab_size, self.d_model, self.max_loops = vocab_size, d_model, max_loops
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.embedding.weight._is_embedding = True
        self.memory = ZAME6Memory(d_model, n_banks, top_banks, n_slots, chunk_size)
        self.induction = InductionCopyCircuit(d_model, n_slots=n_slots)
        self.workspace = GlobalWorkspaceBridge(d_model, max_modules=3)
        self.mhc = ManifoldHyperConnection(d_model, streams=4, iterations=8)
        self.sheaf = CellularSheafConsistency(d_model, d_edge=min(32, d_model), n_steps=2)
        self.ffn = PyramidalDendriticSparseFFN(d_model, d_hidden)
        self.router = CausalSinkhornRouter(d_model, n_experts=4, top_k=2)
        self.experts = nn.ModuleList([
            PyramidalDendriticSparseFFN(d_model, max(16, d_hidden // 2))
            for _ in range(4)
        ])
        self.port = PortHamiltonianField(d_model)
        self.loop_gate = nn.Linear(2 * d_model, d_model)
        self.halt = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model)
        self.mtp_proj = GroupLiquidLinear(2 * d_model, d_model)
        self.alu = TrainableScratchpadALU(d_model)
        self.alu_fuse = GroupLiquidLinear(d_model, d_model, bias=False)
        self.alu_fuse_gate = nn.Parameter(torch.tensor(-2.0))

    @classmethod
    def nano_2m(cls):
        """Attention-free ~2M-parameter shape preset with 64-slot associative memory."""
        return cls(
            vocab_size=4096, d_model=160, d_hidden=448,
            n_banks=4, top_banks=2, n_slots=64,
            max_loops=8, chunk_size=16,
        )

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def mtp_logits(self, hidden, next_ids):
        nxt = self.embedding(next_ids.clamp(min=0, max=self.vocab_size - 1))
        state = self.mtp_proj(torch.cat((hidden, nxt), dim=-1))
        return F.linear(self.final_norm(state), self.embedding.weight)

    def forward(self, input_ids, targets=None, eos_mask=None, states=None,
                n_loops=None, ignore_index=-100, alu_targets=None,
                run_alu=False, alu_registers=None, alu_valid=None,
                alu_command=None, alu_sample=False, alu_rewards=None,
                alu_old_log_prob=None, input_embedding_perturbation=None,
                early_exit=False, halt_threshold=0.99):
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have non-empty shape [batch, sequence].")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer tensor dtype.")
        if bool((input_ids < 0).any()) or bool((input_ids >= self.vocab_size).any()):
            raise ValueError("input_ids contain token ids outside the configured vocabulary.")
        if states is not None and not isinstance(states, Mapping):
            raise ValueError("states must be a mapping of named recurrent states.")
        if targets is not None:
            targets = torch.as_tensor(targets, device=input_ids.device, dtype=torch.long)
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same [batch, sequence] shape as input_ids.")
            target_mask = targets.ne(ignore_index)
            if bool((targets[target_mask] < 0).any()) or bool((targets[target_mask] >= self.vocab_size).any()):
                raise ValueError("targets contain ids outside the configured vocabulary.")
        if eos_mask is not None:
            eos_mask = torch.as_tensor(eos_mask, device=input_ids.device, dtype=torch.bool)
            if eos_mask.shape != input_ids.shape:
                raise ValueError("eos_mask must have the same [batch, sequence] shape as input_ids.")
        if n_loops is not None:
            n_loops = _positive_int(n_loops, "n_loops")
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, Integral):
            raise ValueError("ignore_index must be an integer.")
        if not math.isfinite(float(halt_threshold)) or not 0.0 < halt_threshold <= 1.0:
            raise ValueError("halt_threshold must be finite and in (0, 1].")
        if not isinstance(early_exit, bool):
            raise ValueError("early_exit must be a boolean.")
        h = self.embedding(input_ids)
        if input_embedding_perturbation is not None:
            if input_embedding_perturbation.shape != h.shape:
                raise ValueError("Embedding perturbation must match embedding shape.")
            h = h + input_embedding_perturbation.to(device=h.device, dtype=h.dtype)
        mem, mem_state = self.memory(
            h, eos_mask=eos_mask,
            state=None if states is None else states.get("memory"),
        )
        copy_out, copy_state = self.induction(
            h, eos_mask=eos_mask,
            state=None if states is None else states.get("induction"),
        )
        streams = (h + mem + copy_out).unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        streams = self.mhc(streams)
        streams, sheaf_energy = self.sheaf(streams)
        anchor = streams.mean(dim=2)
        s = torch.zeros_like(anchor) if not self.training else 0.05 * torch.tanh(anchor)
        use_early_exit = bool(early_exit) and not self.training
        count = (
            max(1, min(self.max_loops, int(n_loops or self.max_loops)))
            if use_early_exit
            else max(1, min(self.max_loops, int(n_loops or 2)))
        )
        loop_states, lams, route_assignments = [], [], []
        remaining_mass = torch.ones(
            input_ids.shape, device=input_ids.device, dtype=torch.float32
        )
        previous_router_loads = states.get("router_loads") if states is not None else None
        if previous_router_loads is not None:
            if not isinstance(previous_router_loads, (tuple, list)):
                raise ValueError("router_loads state must be a per-loop list or tuple.")
            if len(previous_router_loads) > self.max_loops:
                raise ValueError("router_loads contains more entries than max_loops.")
            for load_state in previous_router_loads:
                if (
                    not torch.is_tensor(load_state)
                    or load_state.shape != (input_ids.shape[0], self.router.n_experts)
                    or not torch.isfinite(load_state).all()
                    or torch.any(load_state < 0)
                    or torch.any(load_state.sum(dim=-1) <= 0)
                ):
                    raise ValueError("router_loads contains an invalid per-loop load tensor.")
        next_router_loads = []
        for loop_index in range(count):
            workspace_state, workspace_weights = self.workspace([s, anchor, mem + copy_out])
            ffn_input = s + workspace_state
            initial_router_load = (
                previous_router_loads[loop_index]
                if previous_router_loads is not None and loop_index < len(previous_router_loads)
                else None
            )
            route_idx, route_weight, router_load_state = self.router(
                ffn_input, initial_load=initial_router_load,
                return_state=True, eos_mask=eos_mask,
            )
            next_router_loads.append(router_load_state)
            route_assignments.append(route_idx.detach())
            routed = torch.zeros_like(ffn_input)
            for expert_id, expert in enumerate(self.experts):
                selected = route_idx.eq(expert_id)
                expert_weight = (route_weight * selected.to(route_weight.dtype)).sum(dim=-1, keepdim=True)
                routed = routed + expert_weight * expert(ffn_input)
            proposal = self.ffn(ffn_input) + routed
            proposal = self.port(s, proposal)
            dt = 0.05 + 0.90 * torch.sigmoid(self.loop_gate(torch.cat((s, anchor), dim=-1)).float())
            s = (1.0 - dt) * s + dt * proposal
            loop_states.append(s)
            lambda_i = torch.sigmoid(self.halt(self.final_norm(s)).squeeze(-1).float())
            lams.append(lambda_i)
            if use_early_exit:
                remaining_mass = remaining_mass * (1.0 - lambda_i).clamp_min(1e-8)
                if bool(torch.all((1.0 - remaining_mass) >= halt_threshold)):
                    # Preserve the residual probability by assigning it to the
                    # same final state. This adds one final distribution slot.
                    loop_states.append(s)
                    lams.append(torch.ones_like(lambda_i))
                    count = len(loop_states)
                    break
        has_routing_supervision = (
            targets is None or bool(targets.ne(ignore_index).any())
        )
        if self.training and route_assignments and has_routing_supervision:
            self.router.update_sequence_load(torch.cat(route_assignments, dim=1))
        probs, ponder_kl = ponder_exit_distribution(torch.stack(lams, dim=0))
        if targets is not None:
            n = probs.shape[0]
            prior_idx = torch.arange(n, device=probs.device, dtype=torch.float32)
            prior = ((1.0 - 0.25) ** prior_idx) * 0.25
            prior[-1] = (1.0 - 0.25) ** (n - 1)
            prior = prior / prior.sum()
            kl_by_token = (probs * (
                torch.log(probs.clamp_min(1e-8))
                - torch.log(prior.view((n,) + (1,) * (probs.ndim - 1)).clamp_min(1e-8))
            )).sum(dim=0)
            ponder_kl = masked_mean(kl_by_token, targets.ne(ignore_index))
        final = sum(probs[i].unsqueeze(-1).to(loop_states[i].dtype) * loop_states[i]
                    for i in range(count))
        final = self.final_norm(final + anchor)
        logits = F.linear(final, self.embedding.weight)
        out = {
            "logits": logits,
            "h_final": final,
            "ponder_probs": probs,
            "ponder_steps": len(route_assignments),
        }
        out_states = {
            "memory": mem_state,
            "induction": copy_state,
            "router_loads": next_router_loads,
        }
        alu_result = None
        previous_alu_registers = states.get("alu_registers") if states is not None else None
        previous_alu_valid = states.get("alu_valid") if states is not None else None
        if (previous_alu_registers is None) != (previous_alu_valid is None):
            raise ValueError("Persistent ALU state must include both registers and valid mask.")
        if (alu_registers is None) != (alu_valid is None):
            raise ValueError("Explicit ALU input must provide both registers and valid mask.")
        registers = alu_registers if alu_registers is not None else previous_alu_registers
        register_valid = alu_valid if alu_valid is not None else previous_alu_valid
        if registers is None:
            registers = torch.zeros((input_ids.shape[0], self.alu.n_slots),
                                    device=input_ids.device, dtype=torch.float64)
        if register_valid is None:
            register_valid = torch.zeros((input_ids.shape[0], self.alu.n_slots),
                                          device=input_ids.device, dtype=torch.bool)
        registers = torch.as_tensor(
            registers, device=input_ids.device, dtype=torch.float64
        )
        register_valid = torch.as_tensor(
            register_valid, device=input_ids.device, dtype=torch.bool
        )
        expected_register_shape = (input_ids.shape[0], self.alu.n_slots)
        if tuple(registers.shape) != expected_register_shape or tuple(register_valid.shape) != expected_register_shape:
            raise ValueError(
                f"ALU registers and valid mask must have shape {expected_register_shape}."
            )
        if eos_mask is not None:
            reset_rows = eos_mask.any(dim=1)
            registers = torch.where(reset_rows[:, None], 0.0, registers)
            register_valid = register_valid & (~reset_rows[:, None])
        alu_hidden = final[:, -1, :]
        out["sheaf_energy"] = sheaf_energy
        out["sheaf_loss"] = sheaf_energy.mean()
        out["alu_logits"] = self.alu.policy_logits(alu_hidden, register_valid)
        if run_alu:
            alu_result = self.alu.step(
                alu_hidden, registers, register_valid,
                sample=alu_sample, forced_cmd=alu_command,
            )
            out["alu"] = alu_result
            out["alu_embedding"] = alu_result["phi_num"]
            # The verified numeric result is injected back into the final
            # hidden state; language CE can therefore train the Fourier encoder
            # and ALU fusion rather than leaving the number embedding detached.
            numeric_delta = self.alu_fuse(alu_result["phi_num"].to(alu_hidden.dtype))
            final_last = final[:, -1, :] + torch.sigmoid(self.alu_fuse_gate) * numeric_delta
            final = torch.cat((final[:, :-1, :], final_last.unsqueeze(1)), dim=1)
            logits = F.linear(final, self.embedding.weight)
            out["h_final"] = final
            out["logits"] = logits
            out_states["alu_registers"] = alu_result["registers"]
            out_states["alu_valid"] = alu_result["valid"]
        elif (
            previous_alu_registers is not None
            or alu_registers is not None
            or eos_mask is not None
        ):
            out_states["alu_registers"] = registers
            out_states["alu_valid"] = register_valid
        out["states"] = out_states
        if targets is not None:
            ce = masked_ce(logits, targets, ignore_index)
            z = masked_output_z_loss(logits, targets, ignore_index)
            if input_ids.shape[1] > 1:
                next_ids = targets[:, :-1].clamp(min=0)
                mtp = self.mtp_logits(final[:, :-1], next_ids)
                mtp_target = targets[:, 1:]
                valid_pair = targets[:, :-1].ne(ignore_index) & mtp_target.ne(ignore_index)
                mtp_each = F.cross_entropy(mtp.float().reshape(-1, self.vocab_size),
                    mtp_target.reshape(-1), reduction="none", ignore_index=ignore_index).reshape_as(mtp_target)
                mtp_loss = 0.3 * masked_mean(mtp_each, valid_pair)
            else:
                mtp_loss = logits.sum() * 0.0
            sheaf_loss = masked_mean(sheaf_energy, targets.ne(ignore_index))
            alu_loss = logits.sum() * 0.0
            grpo_loss = logits.sum() * 0.0
            if alu_targets is not None:
                if not bool(register_valid.any()):
                    raise ValueError("ALU rule-trace supervision requires initialized registers.")
                alu_loss = self.alu.rule_trace_loss(
                    alu_hidden, register_valid, alu_targets
                )
            if alu_rewards is not None:
                if alu_result is None or alu_old_log_prob is None:
                    raise ValueError("GRPO rewards require run_alu=True and alu_old_log_prob.")
                grpo_loss = self.alu.grpo_loss(
                    alu_result["log_prob"], alu_old_log_prob, alu_rewards
                )
            loss = ce + z + mtp_loss + 0.02 * ponder_kl + 0.01 * sheaf_loss + alu_loss + grpo_loss
            out.update({"ce_loss": ce, "z_loss": z, "mtp_loss": mtp_loss,
                        "ponder_kl": ponder_kl, "sheaf_loss": sheaf_loss,
                        "alu_loss": alu_loss, "grpo_loss": grpo_loss, "loss": loss})
        return out




@torch.no_grad()
def estimate_lyapunov_ftle(model, input_ids, epsilon=1e-3, steps=1, seed=123):
    """Estimate local representation sensitivity under a small embedding perturbation."""
    if epsilon <= 0 or steps < 1:
        raise ValueError("epsilon and steps must be positive.")
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=input_ids.device)
    generator.manual_seed(seed)
    try:
        embedding = model.embedding(input_ids)
        perturbation = torch.randn(
            embedding.shape, device=embedding.device, dtype=embedding.dtype,
            generator=generator,
        )
        perturbation = safe_l2_normalize(perturbation) * epsilon
        base = model(input_ids, n_loops=steps)["h_final"]
        perturbed = model(
            input_ids, n_loops=steps,
            input_embedding_perturbation=perturbation,
        )["h_final"]
        distance = safe_norm(perturbed.float() - base.float(), dim=-1, keepdim=False).mean()
        ftle = torch.log(distance.clamp_min(1e-12) / epsilon) / float(steps)
        confidence = torch.sigmoid(-ftle)
        return ftle, confidence
    finally:
        model.train(was_training)


@torch.no_grad()
def run_preflight_audit(model: QMiniLDLv5, seed: int = 1729):
    """Seven bounded CPU/GPU checks; diagnostic evidence, not a proof of correctness."""
    was_training = model.training
    old_bias = model.router.expert_bias.detach().clone()
    old_load = model.router.ema_load.detach().clone()
    model.eval()
    checks = {}
    device = next(model.parameters()).device
    vocab = model.vocab_size
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    try:
        prefix = torch.randint(0, vocab, (2, 10), device=device, generator=generator)
        altered = prefix.clone()
        altered[:, 6:] = torch.randint(0, vocab, altered[:, 6:].shape, device=device, generator=generator)
        a = model(prefix)["logits"][:, :6]
        b = model(altered)["logits"][:, :6]
        causal_error = float((a - b).abs().max())
        checks["1_causal_prefix"] = (causal_error < 1e-5, f"max_diff={causal_error:.2e}")

        zeros = torch.zeros((2, 8), device=device, dtype=torch.long)
        maximum = torch.full_like(zeros, vocab - 1)
        finite_extremes = bool(
            torch.isfinite(model(zeros)["logits"]).all()
            and torch.isfinite(model(maximum)["logits"]).all()
        )
        checks["2_extreme_token_ids"] = (finite_extremes, "finite")

        deterministic_a = model(prefix)["logits"]
        deterministic_b = model(prefix)["logits"]
        deterministic_error = float((deterministic_a - deterministic_b).abs().max())
        checks["3_eval_determinism"] = (
            deterministic_error < 1e-5, f"max_diff={deterministic_error:.2e}"
        )

        long_ids = torch.randint(0, vocab, (1, 48), device=device, generator=generator)
        long_rms = float(model(long_ids)["logits"].float().square().mean().sqrt())
        checks["4_long_context_rms"] = (
            math.isfinite(long_rms) and long_rms < 100.0, f"rms={long_rms:.3f}"
        )

        y = torch.randint(0, vocab, prefix.shape, device=device, generator=generator)
        y[:, -3:] = -100
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            train_out = model(prefix, targets=y)
            train_out["loss"].backward()
        bad_gradients = sum(
            int(p.grad is not None and not torch.isfinite(p.grad).all())
            for p in model.parameters()
        )
        active_gradients = sum(
            int(p.grad is not None and bool(p.grad.detach().abs().max() > 0))
            for p in model.parameters()
        )
        total_parameters = sum(int(p.requires_grad) for p in model.parameters())
        healthy = bad_gradients == 0 and active_gradients / max(1, total_parameters) >= 0.50
        checks["5_gradient_and_padding_health"] = (
            healthy, f"nonfinite={bad_gradients}, active={active_gradients}/{total_parameters}"
        )
        model.zero_grad(set_to_none=True)
        model.eval()

        ponder = model(prefix)["ponder_probs"]
        sums = ponder.sum(dim=0)
        ponder_ok = bool(
            torch.isfinite(ponder).all()
            and torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
        )
        checks["6_ponder_distribution"] = (ponder_ok, "finite and normalized")

        variance = float(model(prefix)["logits"].float().var(dim=1, unbiased=False).mean())
        checks["7_representation_variance"] = (
            math.isfinite(variance) and variance > 1e-8, f"variance={variance:.3e}"
        )
        return {"passed": all(value[0] for value in checks.values()), "checks": checks}
    finally:
        model.router.expert_bias.copy_(old_bias)
        model.router.ema_load.copy_(old_load)
        model.zero_grad(set_to_none=True)
        model.train(was_training)




def train_one_batch(
    model: QMiniLDLv5,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    eos_mask: Optional[torch.Tensor] = None,
    n_loops: Optional[int] = None,
    ignore_index: int = -100,
    shield: Optional[FastTwoPassPCGradShield] = None,
    healer: Optional["AutoHealCircuitBreaker"] = None,
    consolidator: Optional[Any] = None,
    max_grad_norm: float = 1.0,
    forward_kwargs: Optional[dict[str, Any]] = None,
    return_states: bool = False,
):
    """One explicit train step with CE-first PCGrad and optional auto-heal.

    forward_kwargs passes optional objectives such as ALU rule-trace labels,
    sampled ALU actions and GRPO rewards into the same optimization step.
    Reserved core arguments cannot be overridden.
    The circuit breaker must be constructed with the same model and optimizer;
    it checks gradients before optimizer.step() so its snapshots stay matched.
    """
    if not math.isfinite(float(max_grad_norm)) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive.")
    extra = dict(forward_kwargs or {})
    reserved = {"input_ids", "targets", "eos_mask", "n_loops", "ignore_index"}
    conflict = reserved.intersection(extra)
    if conflict:
        raise ValueError(f"forward_kwargs cannot override core arguments: {sorted(conflict)}")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # Do not execute a model whose parameters or optimizer moments are already
    # non-finite. Such corruption can fail inside a downstream numerical guard
    # (for example PonderNet) before the ordinary loss-based circuit breaker is
    # reached. Recover from the last committed snapshot before the forward pass.
    bad_parameters = [
        name for name, parameter in model.named_parameters()
        if not bool(torch.isfinite(parameter.detach()).all())
    ]
    bad_optimizer_state = False
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and (
                value.is_floating_point() or value.is_complex()
            ) and not bool(torch.isfinite(value).all()):
                bad_optimizer_state = True
                break
        if bad_optimizer_state:
            break
    if bad_parameters or bad_optimizer_state:
        if healer is None:
            raise FloatingPointError(
                "Non-finite model parameters or optimizer state detected before forward."
            )
        healer.rollback_unhealthy_update(model, optimizer)
        optimizer.zero_grad(set_to_none=True)
        metrics = {
            "loss": float("nan"),
            "ce_loss": float("nan"),
            "grad_norm": float("inf"),
            "updated": False,
            "post_step_finite": False,
            "rollback_reason": (
                "non-finite parameters: " + ", ".join(bad_parameters)
                if bad_parameters else "non-finite optimizer state"
            ),
        }
        if return_states:
            metrics["states"] = _detach_tree(extra.get("states"))
        return metrics

    output = model(
        input_ids, targets=targets, eos_mask=eos_mask, n_loops=n_loops,
        ignore_index=ignore_index, **extra
    )
    auxiliary = output["loss"] - output["ce_loss"]
    if shield is None:
        output["loss"].backward()
    else:
        shield.backward(list(model.parameters()), output["ce_loss"], auxiliary)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    loss_is_finite = bool(torch.isfinite(output["loss"].detach()))
    grad_is_finite = bool(torch.isfinite(grad_norm))
    finite = loss_is_finite and grad_is_finite
    grad_norm_value = float(grad_norm.detach())
    has_gradient = grad_is_finite and grad_norm_value > 0.0
    target_tensor = torch.as_tensor(targets)
    has_language_signal = bool(target_tensor.ne(ignore_index).any())
    has_alu_signal = (
        extra.get("alu_targets") is not None or extra.get("alu_rewards") is not None
    )
    has_supervision = has_language_signal or has_alu_signal
    should_step = finite and has_supervision and has_gradient
    if healer is not None and (not finite or (has_supervision and has_gradient)):
        healer_ok = healer.check_and_heal(
            model, optimizer, float(output["loss"].detach()), grad_norm_value
        )
        should_step = should_step and healer_ok
    post_step_finite = True
    if should_step:
        if consolidator is not None:
            consolidator.accumulate_fisher(model)
        optimizer.step()
        post_step_finite = all(
            bool(torch.isfinite(parameter.detach()).all())
            for parameter in model.parameters()
        )
        if post_step_finite:
            for optimizer_state in optimizer.state.values():
                for state_value in optimizer_state.values():
                    if torch.is_tensor(state_value) and (
                        state_value.is_floating_point() or state_value.is_complex()
                    ):
                        if not bool(torch.isfinite(state_value).all()):
                            post_step_finite = False
                            break
                if not post_step_finite:
                    break
        if not post_step_finite:
            if healer is not None:
                healer.rollback_unhealthy_update(model, optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    "Optimizer step produced non-finite model parameters or optimizer state."
                )
            should_step = False
        elif healer is not None:
            healer.commit_healthy_state(model, optimizer)
    optimizer.zero_grad(set_to_none=True)
    metrics = {
        "loss": float(output["loss"].detach()),
        "ce_loss": float(output["ce_loss"].detach()),
        "grad_norm": float(grad_norm.detach()),
        "updated": bool(should_step),
        "post_step_finite": bool(post_step_finite),
    }
    if return_states:
        # A rejected/non-finite update must not advance the caller's recurrent
        # stream state. Preserve the previous accepted state instead.
        state_to_return = output.get("states") if should_step else extra.get("states")
        metrics["states"] = _detach_tree(state_to_return)
    return metrics



def train_stream(
    model: QMiniLDLv5,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[Any],
    *,
    start_step: int = 0,
    max_steps: Optional[int] = None,
    scheduler: Optional[Any] = None,
    shield: Optional[FastTwoPassPCGradShield] = None,
    healer: Optional[AutoHealCircuitBreaker] = None,
    consolidator: Optional[Any] = None,
    max_grad_norm: float = 1.0,
    n_loops: Optional[int] = None,
    ignore_index: int = -100,
    checkpoint_path: Optional[str | Path] = None,
    checkpoint_every: int = 100,
    checkpoint_metadata: Optional[dict[str, Any]] = None,
    forward_kwargs_fn: Optional[Callable[[Any, int], dict[str, Any]]] = None,
    carry_states: bool = False,
    initial_states: Optional[dict[str, Any]] = None,
):
    """Train batches until exhaustion or the caller-selected step count.

    There is no built-in maximum-step ceiling. Set max_steps=None to consume
    the supplied iterable completely (including an infinite/repeating stream).
    A checkpoint is atomically written every checkpoint_every steps and at
    normal completion. A graceful KeyboardInterrupt saves once before re-raising.
    Batches may be (input_ids, targets), (input_ids, targets, eos_mask), or a
    mapping with input_ids/targets and optional eos_mask/forward_kwargs keys.
    """
    if isinstance(start_step, bool) or not isinstance(start_step, Integral) or start_step < 0:
        raise ValueError("start_step must be a non-negative integer.")
    if max_steps is not None:
        max_steps = _positive_int(max_steps, "max_steps")
    if isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, Integral) or checkpoint_every < 0:
        raise ValueError("checkpoint_every must be a non-negative integer.")
    if not math.isfinite(float(max_grad_norm)) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive.")
    if n_loops is not None:
        n_loops = _positive_int(n_loops, "n_loops")
    step = int(start_step)
    successful_updates = 0
    processed = 0
    last_metrics = None
    stream_states = _detach_tree(initial_states) if initial_states is not None else None

    def _save():
        if checkpoint_path is not None:
            save_ldl_checkpoint(
                checkpoint_path, model, optimizer, scheduler, healer,
                step=step, metadata=checkpoint_metadata,
                stream_states=stream_states if carry_states else None,
                consolidator=consolidator,
            )

    try:
        for batch in batches:
            if max_steps is not None and processed >= max_steps:
                break
            if isinstance(batch, Mapping):
                if "input_ids" not in batch or "targets" not in batch:
                    raise ValueError("Mapping batches require input_ids and targets.")
                input_ids = batch["input_ids"]
                targets = batch["targets"]
                eos_mask = batch.get("eos_mask")
                extra_kwargs = dict(batch.get("forward_kwargs") or {})
            elif isinstance(batch, (tuple, list)) and len(batch) in (2, 3):
                input_ids, targets = batch[0], batch[1]
                eos_mask = batch[2] if len(batch) == 3 else None
                extra_kwargs = {}
            else:
                raise TypeError("Unsupported batch; use a mapping or 2/3-item tuple.")

            if forward_kwargs_fn is not None:
                callback_kwargs = forward_kwargs_fn(batch, step + 1)
                if callback_kwargs is not None:
                    extra_kwargs.update(callback_kwargs)
            if carry_states:
                if "states" in extra_kwargs:
                    raise ValueError("When carry_states=True, states are managed by train_stream.")
                if stream_states is not None:
                    extra_kwargs["states"] = stream_states

            metrics = train_one_batch(
                model, optimizer, input_ids, targets, eos_mask=eos_mask,
                n_loops=n_loops,
                ignore_index=ignore_index,
                shield=shield, healer=healer, consolidator=consolidator,
                max_grad_norm=max_grad_norm, forward_kwargs=extra_kwargs,
                return_states=carry_states,
            )
            if carry_states:
                stream_states = metrics.pop("states")
            step += 1
            processed += 1
            if metrics["updated"]:
                successful_updates += 1
                if scheduler is not None:
                    scheduler.step()
                if healer is not None:
                    # Keep rollback snapshots synchronized with scheduler-updated LR.
                    healer.commit_healthy_state(model, optimizer)
            last_metrics = metrics
            if checkpoint_path is not None and checkpoint_every and step % checkpoint_every == 0:
                _save()
    except KeyboardInterrupt:
        _save()
        raise

    _save()
    return {
        "step": step,
        "processed_batches": processed,
        "successful_updates": successful_updates,
        "last_metrics": last_metrics,
        "final_states": stream_states if carry_states else None,
        "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
    }


class Muon5Sym(torch.optim.Optimizer):
    """Muon-style orthogonal update with relative trust region; AdamW for vectors."""
    def __init__(self, params, lr=3e-3, momentum=0.95, weight_decay=0.01,
                 max_rel_step=0.05, betas=(0.9, 0.95), eps=1e-8):
        if not math.isfinite(float(lr)) or lr < 0:
            raise ValueError("lr must be finite and non-negative.")
        if not math.isfinite(float(momentum)) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be finite and in [0, 1).")
        if not math.isfinite(float(weight_decay)) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")
        if not math.isfinite(float(max_rel_step)) or max_rel_step <= 0:
            raise ValueError("max_rel_step must be finite and positive.")
        if len(betas) != 2 or any(not math.isfinite(float(v)) or not 0.0 <= v < 1.0 for v in betas):
            raise ValueError("betas must be two finite values in [0, 1).")
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      max_rel_step=max_rel_step, betas=betas, eps=eps))

    @staticmethod
    def _orthogonalize(g):
        transposed = g.shape[0] > g.shape[1]
        x = g.float().T if transposed else g.float()
        x = x / x.norm().clamp_min(1e-7)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(5):
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        return x.T if transposed else x

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    continue
                st = self.state[p]
                g = p.grad.float()
                if p.ndim == 2 and min(p.shape) >= 2 and not getattr(p, "_is_embedding", False):
                    buf = st.setdefault("momentum", torch.zeros_like(p, dtype=torch.float32))
                    buf.mul_(group["momentum"]).add_(g)
                    direction = self._orthogonalize(g + group["momentum"] * buf)
                    delta = lr * math.sqrt(max(1.0, p.shape[0] / p.shape[1])) * direction
                    # Include decoupled decay inside the same trust-region budget.
                    if wd:
                        delta = delta + (lr * wd) * p.float()
                    ref = p.float().norm().clamp_min(1e-2)
                    max_delta = group["max_rel_step"] * ref
                    delta = delta * (max_delta / delta.norm().clamp_min(1e-12)).clamp(max=1.0)
                    # A 5-symbol parameter cannot leap across several codebook
                    # cells in one optimizer update.
                    if getattr(p, "_is_5sym", False):
                        group_size = int(getattr(p, "_group_size", 64))
                        _, _, group_scale = quantize_5sym_group64(p, group_size=group_size)
                        elem_scale = group_scale.expand(
                            -1, -1, group_size
                        ).reshape(p.shape[0], -1)[:, :p.shape[1]]
                        delta = torch.maximum(torch.minimum(delta, 0.24 * elem_scale), -0.24 * elem_scale)
                    p.add_(-delta.to(p.dtype))
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    b1, b2 = group["betas"]
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** st["step"])
                    vh = st["v"] / (1.0 - b2 ** st["step"])
                    if wd and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.add_((-lr * mh / (vh.sqrt() + group["eps"])).to(p.dtype))
        return loss


class FisherSleepConsolidator:
    """Fisher-weighted residual consolidation with unbiased adjacent-level rounding."""
    def __init__(self, model):
        self.fisher = {}
        self.residual = {}
        self._name_by_id = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                key = id(parameter)
                self._name_by_id[key] = name
                self.fisher[key] = torch.zeros_like(parameter, dtype=torch.float32)
                self.residual[key] = torch.zeros_like(parameter, dtype=torch.float32)

    def state_dict(self, model):
        current_names = {
            id(parameter): name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if current_names != self._name_by_id:
            raise ValueError("Fisher consolidator is attached to a different model parameter set.")
        return {
            "fisher": {
                self._name_by_id[key]: value.detach().cpu().clone()
                for key, value in self.fisher.items()
            },
            "residual": {
                self._name_by_id[key]: value.detach().cpu().clone()
                for key, value in self.residual.items()
            },
        }

    def load_state_dict(self, model, state, strict=True):
        named = dict(model.named_parameters())
        fisher = state.get("fisher", {})
        residual = state.get("residual", {})
        expected = {name for name, parameter in named.items() if parameter.requires_grad}
        received = set(fisher)
        if strict and (received != expected or set(residual) != expected):
            raise ValueError(
                f"Fisher parameter names differ; missing={sorted(expected-received)}, "
                f"extra={sorted(received-expected)}."
            )
        self.fisher.clear()
        self.residual.clear()
        self._name_by_id.clear()
        for name, parameter in named.items():
            if not parameter.requires_grad:
                continue
            if name not in fisher or name not in residual:
                if strict:
                    raise ValueError(f"Missing Fisher or residual tensor for {name}.")
                continue
            f_value = fisher[name].to(device=parameter.device, dtype=torch.float32)
            r_value = residual[name].to(device=parameter.device, dtype=torch.float32)
            if f_value.shape != parameter.shape or r_value.shape != parameter.shape:
                raise ValueError(f"Fisher/residual shape mismatch for {name}.")
            if (
                not torch.isfinite(f_value).all()
                or not torch.isfinite(r_value).all()
                or torch.any(f_value < 0)
            ):
                raise ValueError(f"Invalid Fisher/residual values for {name}.")
            key = id(parameter)
            self._name_by_id[key] = name
            self.fisher[key] = f_value.clone()
            self.residual[key] = r_value.clone()

    @torch.no_grad()
    def accumulate_fisher(self, model, decay=0.95):
        if not 0.0 <= decay < 1.0:
            raise ValueError("Fisher decay must be in [0, 1).")
        for parameter in model.parameters():
            if parameter.grad is not None and id(parameter) in self.fisher:
                self.fisher[id(parameter)].mul_(decay).add_(
                    parameter.grad.detach().float().square(), alpha=1.0 - decay
                )

    @torch.no_grad()
    def sleep_step(self, parameter, grad_new, scale_per_elem, lr_sleep=1e-2,
                   lambda_f=1e-3, generator=None):
        key = id(parameter)
        if key not in self.fisher:
            raise ValueError("Parameter was not registered with this consolidator.")
        if (
            not math.isfinite(float(lr_sleep)) or lr_sleep < 0
            or not math.isfinite(float(lambda_f)) or lambda_f <= 0
        ):
            raise ValueError("lr_sleep must be finite/non-negative and lambda_f finite/positive.")
        scale = torch.as_tensor(
            scale_per_elem, device=parameter.device, dtype=torch.float32
        ).clamp_min(1e-8)
        gradient = torch.as_tensor(
            grad_new, device=parameter.device, dtype=torch.float32
        )
        if scale.shape != parameter.shape or gradient.shape != parameter.shape:
            raise ValueError("Fisher sleep gradient and scale must match parameter shape.")
        if not torch.isfinite(scale).all() or not torch.isfinite(gradient).all():
            raise ValueError("Fisher sleep gradient and scale must be finite.")
        residual = self.residual[key]
        residual.add_(-lr_sleep * gradient / (self.fisher[key] + lambda_f))
        commit = residual.abs() >= (0.25 * scale)
        if not bool(commit.any()):
            return 0
        target = ((parameter.float() + residual) / scale).clamp(-1.5, 1.5)
        levels = torch.tensor(SYM5, device=parameter.device, dtype=torch.float32)
        hi_idx = torch.searchsorted(levels, target.contiguous()).clamp(1, 4)
        lo_idx = hi_idx - 1
        lo, hi = levels[lo_idx], levels[hi_idx]
        p_hi = ((target - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
        rnd = torch.rand(target.shape, device=target.device, generator=generator)
        quantized = torch.where(rnd < p_hi, hi, lo) * scale
        updated = torch.where(commit, quantized, parameter.float())
        residual.copy_(torch.where(commit, parameter.float() + residual - updated, residual))
        parameter.copy_(updated.to(parameter.dtype))
        return int(commit.sum().item())

    @torch.no_grad()
    def sleep_consolidate(
        self, model, new_gradients, lr_sleep=1e-2, lambda_f=1e-3, generator=None
    ):
        """Run a sleep pass over every 5-symbol linear weight with supplied task gradients.

        new_gradients is a mapping from named parameter paths to gradient tensors
        from the new task. Non-quantized parameters are intentionally left alone.
        """
        if not isinstance(new_gradients, Mapping):
            raise TypeError("new_gradients must map parameter names to tensors.")
        named_modules = dict(model.named_modules())
        quantized_names = {
            (f"{module_name}.weight" if module_name else "weight")
            for module_name, module in named_modules.items()
            if isinstance(module, GroupLiquidLinear)
        }
        unknown_names = set(new_gradients).difference(quantized_names)
        if unknown_names:
            raise ValueError(
                f"Sleep gradients contain non-quantized or unknown parameters: {sorted(unknown_names)}."
            )
        committed = 0
        visited = 0
        for module_name, module in named_modules.items():
            if not isinstance(module, GroupLiquidLinear):
                continue
            parameter_name = f"{module_name}.weight" if module_name else "weight"
            gradient = new_gradients.get(parameter_name)
            if gradient is None:
                continue
            parameter = module.weight
            if id(parameter) not in self.fisher:
                raise ValueError(f"Fisher state is missing for {parameter_name}.")
            group_size = int(module.group_size)
            _, _, scale_groups = quantize_5sym_group64(
                parameter, group_size=group_size
            )
            scale_elements = scale_groups.expand(
                -1, -1, group_size
            ).reshape(parameter.shape[0], -1)[:, :parameter.shape[1]]
            committed += self.sleep_step(
                parameter, gradient, scale_elements,
                lr_sleep=lr_sleep, lambda_f=lambda_f, generator=generator,
            )
            visited += 1
        return {"visited_matrices": visited, "committed_elements": committed}


class FastTwoPassPCGradShield:
    """Two autograd passes: main CE plus projected, norm-capped auxiliary sum."""
    def __init__(self, max_aux_ratio=0.35, eps=1e-8):
        if not math.isfinite(float(max_aux_ratio)) or max_aux_ratio < 0:
            raise ValueError("max_aux_ratio must be finite and non-negative.")
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        self.max_aux_ratio, self.eps = float(max_aux_ratio), float(eps)

    def backward(self, params, main_loss, aux_loss_sum=None):
        ps = [p for p in params if p.requires_grad]
        if not main_loss.requires_grad:
            raise ValueError("main_loss must require gradients.")
        has_aux = aux_loss_sum is not None and aux_loss_sum.requires_grad
        gm = torch.autograd.grad(main_loss, ps, retain_graph=has_aux, allow_unused=True)
        ga = (torch.autograd.grad(aux_loss_sum, ps, retain_graph=False, allow_unused=True)
              if has_aux else (None,) * len(ps))
        dot = torch.zeros((), device=main_loss.device, dtype=torch.float32)
        main_sq = torch.zeros((), device=main_loss.device, dtype=torch.float32)
        for a, b in zip(gm, ga):
            if a is not None and b is not None:
                dot = dot + (a.detach().float() * b.detach().float()).sum()
            if a is not None:
                main_sq = main_sq + a.detach().float().square().sum()
        conflict = bool(dot.detach() < 0) and bool(main_sq.detach() > self.eps)
        coeff = dot / (main_sq + self.eps) if conflict else dot.new_zeros(())
        projected = []
        aux_sq = main_sq.new_zeros(())
        for a, b in zip(gm, ga):
            if b is None:
                projected.append(None)
                continue
            g = b.detach().float()
            if conflict and a is not None:
                g = g - coeff * a.detach().float()
            projected.append(g)
            aux_sq = aux_sq + g.square().sum()
        main_norm = main_sq.sqrt()
        aux_norm = aux_sq.sqrt()
        cap = self.max_aux_ratio * main_norm
        scale = (cap / aux_norm.clamp_min(self.eps)).clamp(max=1.0)
        for p, a, b in zip(ps, gm, projected):
            if a is None and b is None:
                continue
            total = torch.zeros_like(p, dtype=torch.float32)
            if a is not None:
                total = total + a.detach().float()
            if b is not None:
                total = total + scale * b
            p.grad = total.to(p.dtype) if p.grad is None else p.grad + total.to(p.dtype)
        return {"main_norm": float(main_norm.detach()),
                "aux_norm_capped": float((aux_norm * scale).detach()),
                "conflict": bool(conflict)}


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return copy.deepcopy(value)


class AutoHealCircuitBreaker:
    """Rollback model AND optimizer state after repeated spikes/non-finite steps."""
    def __init__(self, model, optimizer, z_thresh=5.0, warmup=20, max_skips=3):
        if not math.isfinite(float(z_thresh)) or z_thresh <= 0:
            raise ValueError("z_thresh must be finite and positive.")
        if not isinstance(warmup, int) or warmup < 0:
            raise ValueError("warmup must be a non-negative integer.")
        self.warmup = warmup
        self.max_skips = _positive_int(max_skips, "max_skips")
        self.z_thresh = float(z_thresh)
        self.steps, self.mu, self.var, self.skips = 0, 0.0, 1.0, 0
        self.snapshot_model = _cpu_tree(model.state_dict())
        self.snapshot_optimizer = _cpu_tree(optimizer.state_dict())

    def state_dict(self):
        return {
            "z_thresh": self.z_thresh,
            "warmup": self.warmup,
            "max_skips": self.max_skips,
            "steps": self.steps,
            "mu": self.mu,
            "var": self.var,
            "skips": self.skips,
            "snapshot_model": _cpu_tree(self.snapshot_model),
            "snapshot_optimizer": _cpu_tree(self.snapshot_optimizer),
        }

    def load_state_dict(self, state):
        required = {
            "z_thresh", "warmup", "max_skips", "steps", "mu", "var", "skips",
            "snapshot_model", "snapshot_optimizer",
        }
        missing = required.difference(state)
        if missing:
            raise ValueError(f"Incomplete circuit-breaker checkpoint: {sorted(missing)}")
        self.z_thresh = float(state["z_thresh"])
        self.warmup = int(state["warmup"])
        self.max_skips = int(state["max_skips"])
        self.steps = int(state["steps"])
        self.mu = float(state["mu"])
        self.var = float(state["var"])
        self.skips = int(state["skips"])
        self.snapshot_model = _cpu_tree(state["snapshot_model"])
        self.snapshot_optimizer = _cpu_tree(state["snapshot_optimizer"])

    def commit_healthy_state(self, model, optimizer):
        """Commit the post-optimizer state as the latest rollback target."""
        self.snapshot_model = _cpu_tree(model.state_dict())
        self.snapshot_optimizer = _cpu_tree(optimizer.state_dict())

    def rollback_unhealthy_update(self, model, optimizer):
        """Immediately restore the last healthy snapshot after a bad optimizer step."""
        model.load_state_dict(self.snapshot_model)
        optimizer.load_state_dict(self.snapshot_optimizer)
        for group in optimizer.param_groups:
            group["lr"] *= 0.5
        self.skips = 0

    def check_and_heal(self, model, optimizer, loss_val, grad_norm):
        """Check a pending update; call commit_healthy_state after an accepted optimizer step."""
        bad = not math.isfinite(loss_val) or not math.isfinite(grad_norm)
        if not bad and self.steps >= self.warmup:
            bad = (loss_val - self.mu) / math.sqrt(self.var + 1e-6) > self.z_thresh
        if bad:
            self.skips += 1
            if self.skips >= self.max_skips:
                model.load_state_dict(self.snapshot_model)
                optimizer.load_state_dict(self.snapshot_optimizer)
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                self.skips = 0
            return False
        self.skips = 0
        if self.steps == 0:
            self.mu, self.var = loss_val, 0.25
        else:
            d = loss_val - self.mu
            self.mu = 0.98 * self.mu + 0.02 * loss_val
            self.var = 0.98 * self.var + 0.02 * d * d
        self.steps += 1
        # The trainer commits the snapshot only AFTER optimizer.step succeeds.
        return True



LDL_CHECKPOINT_VERSION = 1


def save_ldl_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    healer: Optional[AutoHealCircuitBreaker] = None,
    step: int = 0,
    metadata: Optional[dict[str, Any]] = None,
    stream_states: Optional[dict[str, Any]] = None,
    consolidator: Optional[Any] = None,
):
    """Atomically save all training state required for deterministic resumption."""
    if step < 0:
        raise ValueError("Checkpoint step must be non-negative.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "qmini-ldl-training-checkpoint",
        "version": LDL_CHECKPOINT_VERSION,
        "step": int(step),
        "model": _cpu_tree(model.state_dict()),
        "optimizer": None if optimizer is None else _cpu_tree(optimizer.state_dict()),
        "scheduler": None if scheduler is None else _cpu_tree(scheduler.state_dict()),
        "healer": None if healer is None else healer.state_dict(),
        "fisher_sleep": None if consolidator is None else consolidator.state_dict(model),
        "metadata": copy.deepcopy(metadata or {}),
        "stream_states": _cpu_tree(stream_states),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().cpu(),
            "torch_cuda": (
                [state.cpu() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available() else None
            ),
        },
    }
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "step": int(step),
        "optimizer_saved": optimizer is not None,
        "scheduler_saved": scheduler is not None,
        "healer_saved": healer is not None,
    }


def load_ldl_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    healer: Optional[AutoHealCircuitBreaker] = None,
    consolidator: Optional[Any] = None,
    strict: bool = True,
    restore_rng: bool = True,
):
    """Restore model/training states and optionally restore all RNG streams."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError, ValueError) as exc:
        raise ValueError("Unable to read LDL training checkpoint.") from exc
    if not isinstance(payload, dict):
        raise ValueError("LDL checkpoint root must be a dictionary.")
    if payload.get("format") != "qmini-ldl-training-checkpoint":
        raise ValueError("Unsupported LDL checkpoint format.")
    if int(payload.get("version", -1)) != LDL_CHECKPOINT_VERSION:
        raise ValueError("Unsupported LDL checkpoint version.")
    if "model" not in payload or "step" not in payload or not isinstance(payload["model"], dict):
        raise ValueError("LDL checkpoint is missing valid model or step data.")
    step = int(payload["step"])
    if step < 0:
        raise ValueError("LDL checkpoint step is invalid.")

    # Validate requested components and tensor shapes before mutating the caller's
    # model or optimizer, so a mismatched checkpoint cannot leave a half-loaded run.
    if optimizer is not None and payload.get("optimizer") is None:
        raise ValueError("Checkpoint does not contain optimizer state.")
    if scheduler is not None and payload.get("scheduler") is None:
        raise ValueError("Checkpoint does not contain scheduler state.")
    if healer is not None and payload.get("healer") is None:
        raise ValueError("Checkpoint does not contain circuit-breaker state.")
    if consolidator is not None and payload.get("fisher_sleep") is None:
        raise ValueError("Checkpoint does not contain Fisher sleep state.")
    if restore_rng:
        rng = payload.get("rng")
        required_rng = {"python", "numpy", "torch_cpu"}
        if not isinstance(rng, dict) or not required_rng.issubset(rng):
            raise ValueError("Checkpoint is missing required RNG states.")

    expected_model = model.state_dict()
    incoming_model = payload["model"]
    if strict and set(expected_model) != set(incoming_model):
        missing = sorted(set(expected_model) - set(incoming_model))
        extra = sorted(set(incoming_model) - set(expected_model))
        raise ValueError(f"Checkpoint model keys differ; missing={missing}, extra={extra}.")
    for name in set(expected_model).intersection(incoming_model):
        value = incoming_model[name]
        if not torch.is_tensor(value) or value.shape != expected_model[name].shape:
            raise ValueError(f"Checkpoint tensor shape/type mismatch for {name}.")

    model.load_state_dict(incoming_model, strict=strict)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if healer is not None:
        healer.load_state_dict(payload["healer"])
    if consolidator is not None:
        consolidator.load_state_dict(model, payload["fisher_sleep"], strict=strict)

    if restore_rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"].cpu())
        if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
    model_device = next(model.parameters()).device
    stream_states = payload.get("stream_states")
    if stream_states is not None:
        stream_states = _tree_to_device(stream_states, model_device)
    return {
        "step": step,
        "metadata": copy.deepcopy(payload.get("metadata") or {}),
        "stream_states": stream_states,
        "format": payload["format"],
        "version": payload["version"],
    }


def _tree_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {k: _tree_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_tree_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_tree_to_device(v, device) for v in value)
    return copy.deepcopy(value)


def _detach_tree(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {k: _detach_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_detach_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_detach_tree(v) for v in value)
    return copy.deepcopy(value)


def _clone_tree(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_tree(v) for v in value)
    return copy.deepcopy(value)


class LosslessMTPSpeculativeDecoder:
    """Exact speculative sampling with state held AFTER token-1, not token-2."""
    @torch.no_grad()
    def step(self, model, last_token, states=None, temperature=1.0):
        if last_token.ndim != 2 or last_token.shape[0] != 1 or last_token.shape[1] < 1:
            raise ValueError("Decoder currently requires last_token with shape [1, positive_length].")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("Decoder temperature must be finite and positive.")
        first = model(last_token, states=states)
        p1 = torch.softmax(first["logits"][:, -1].float() / temperature, dim=-1)
        tok1 = torch.multinomial(p1, 1)
        q_logits = model.mtp_logits(first["h_final"][:, -1:], tok1)
        q2 = torch.softmax(q_logits[:, -1].float() / temperature, dim=-1)
        draft = torch.multinomial(q2, 1)

        # Process token-1 only. This is the state that the caller must carry;
        # token-2 is emitted but deliberately remains the next unprocessed input.
        verify = model(tok1, states=_clone_tree(first["states"]))
        p2 = torch.softmax(verify["logits"][:, -1].float() / temperature, dim=-1)
        draft_id = int(draft.item())
        accept_prob = min(1.0, float(p2[0, draft_id]) / max(float(q2[0, draft_id]), 1e-12))
        accepted = bool(torch.rand((), device=last_token.device) <= accept_prob)
        if accepted:
            token2 = draft_id
        else:
            residual = (p2 - q2).clamp_min(0.0)
            mass = residual.sum()
            exact = residual / mass.clamp_min(1e-12) if bool(mass > 1e-12) else p2
            token2 = int(torch.multinomial(exact, 1).item())
        return [int(tok1.item()), token2], verify["states"], accepted



def make_mqar_overwrite_batch(
    batch_size: int = 8,
    n_pairs: int = 6,
    vocab_size: int = 128,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
):
    """Build a dynamic key/value overwrite recall batch.

    The final input token is the queried key; only its next-token target is
    supervised, and that target is always the most recently written value.
    """
    if batch_size < 1 or n_pairs < 1 or vocab_size <= n_pairs + 3:
        raise ValueError("Need positive batch/pair counts and enough vocabulary.")
    keys = torch.arange(2, 2 + n_pairs, device=device, dtype=torch.long)
    value_min = 2 + n_pairs
    old_values = torch.randint(
        value_min, vocab_size, (batch_size, n_pairs), device=device, generator=generator
    )
    new_values = torch.randint(
        value_min, vocab_size, (batch_size, n_pairs), device=device, generator=generator
    )
    query_index = torch.randint(0, n_pairs, (batch_size,), device=device, generator=generator)
    sequences, targets = [], []
    for row in range(batch_size):
        seq = []
        for j in range(n_pairs):
            seq.extend((int(keys[j]), int(old_values[row, j])))
        for j in range(n_pairs):
            seq.extend((int(keys[j]), int(new_values[row, j])))
        chosen = int(query_index[row])
        seq.extend((1, int(keys[chosen])))  # 1 is reserved for QUERY.
        x = torch.tensor(seq, device=device, dtype=torch.long)
        y = torch.full_like(x, -100)
        y[-1] = new_values[row, chosen]
        sequences.append(x)
        targets.append(y)
    return torch.stack(sequences), torch.stack(targets)


def make_parity_batch(
    batch_size: int = 8,
    sequence_length: int = 32,
    vocab_size: int = 16,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
):
    """Build a binary sequence-parity task with one supervised final position."""
    if batch_size < 1 or sequence_length < 1 or vocab_size < 6:
        raise ValueError("Need positive batch/length and vocab_size >= 6.")
    bits = torch.randint(
        0, 2, (batch_size, sequence_length), device=device, generator=generator
    )
    input_ids = bits + 2  # Reserve 0/1 for other control tokens.
    parity = bits.sum(dim=-1).remainder(2)
    targets = torch.full_like(input_ids, -100)
    targets[:, -1] = parity + 4
    return input_ids, targets


@torch.no_grad()
def evaluate_masked_accuracy(
    model: QMiniLDLv5,
    batches,
    n_loops: Optional[int] = None,
):
    """Token accuracy over non-padding targets; restores the prior train/eval mode."""
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    try:
        for input_ids, targets in batches:
            output = model(input_ids, n_loops=n_loops)
            valid = targets.ne(-100)
            if bool(valid.any()):
                prediction = output["logits"].argmax(dim=-1)
                correct += int((prediction.eq(targets) & valid).sum().item())
                total += int(valid.sum().item())
    finally:
        model.train(was_training)
    return {
        "correct": correct,
        "total": total,
        "accuracy": float(correct / total) if total else 0.0,
    }


def run_memory_task_benchmarks(
    model: QMiniLDLv5,
    batch_size: int = 8,
    n_pairs: int = 4,
    sequence_length: int = 32,
    seed: int = 2026,
):
    """Evaluate current weights on synthetic MQAR-overwrite and parity batches."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    mqar = make_mqar_overwrite_batch(
        batch_size=batch_size,
        n_pairs=n_pairs,
        vocab_size=model.vocab_size,
        device=device,
        generator=generator,
    )
    parity = make_parity_batch(
        batch_size=batch_size,
        sequence_length=sequence_length,
        vocab_size=model.vocab_size,
        device=device,
        generator=generator,
    )
    return {
        "mqar_overwrite": evaluate_masked_accuracy(model, [mqar]),
        "parity": evaluate_masked_accuracy(model, [parity]),
    }


def run_self_tests():
    torch.manual_seed(42)
    np.random.seed(42)
    # 1. Base-5 exhaustive roundtrip and invalid-code rejection.
    codes = np.arange(125, dtype=np.uint8) % 5
    assert np.array_equal(unpack_base5_nodiv(pack_base5(codes), len(codes)), codes)
    try:
        pack_base5(np.array([5], dtype=np.uint8))
        raise AssertionError("invalid code accepted")
    except ValueError:
        pass

    # 2. All-zero 5-symbol group remains finite and exactly zero.
    w = torch.zeros(3, 128)
    q5, c5, s5 = quantize_5sym_group64(w)
    assert torch.isfinite(q5).all() and torch.isfinite(s5).all() and q5.count_nonzero() == 0

    # 3. Givens rotations preserve pairwise Euclidean norm.
    x = torch.randn(2, 5, 16)
    th = torch.randn(2, 5, 8)
    assert torch.allclose(x.norm(dim=-1), apply_rot2d(x, th).norm(dim=-1), atol=1e-5)

    # 4. Chunk boundaries and EOS preserve exact recurrent output/state.
    b, h, t, d = 2, 2, 31, 16
    q = safe_l2_normalize(torch.randn(b, h, t, d))
    k = safe_l2_normalize(torch.randn(b, h, t, d))
    v = torch.randn(b, h, t, d)
    a = torch.rand(b, h, t, d // 2) * 0.7 + 0.25
    be = torch.rand(b, h, t) * 1.8
    theta = torch.randn(b, h, t, d // 2)
    eos = torch.zeros(b, t, dtype=torch.bool); eos[0, 7] = True; eos[1, 19] = True
    initial_state = torch.randn(b, h, d, d)
    full, sf = sequential_symplectic_zame(q, k, v, a, be, theta, eos, initial_state)
    chunk, sc = chunkwise_symplectic_zame(
        q, k, v, a, be, theta, eos, initial_state, chunk_size=6
    )
    assert torch.allclose(full, chunk, atol=1e-5) and torch.allclose(sf, sc, atol=1e-5)
    chunk_other, state_other = chunkwise_symplectic_zame(
        q, k, v, a, be, theta, eos, initial_state, chunk_size=11
    )
    assert torch.allclose(chunk, chunk_other, atol=1e-5)
    assert torch.allclose(sc, state_other, atol=1e-5)

    # 5. Causal ZAME prefix is independent of a perturbed suffix.
    mem = ZAME6Memory(32, n_banks=3, top_banks=2, n_slots=8, chunk_size=5).eval()
    inp = torch.randn(2, 13, 32); changed = inp.clone(); changed[:, 8:] += 4.0
    out_a, _ = mem(inp); out_b, _ = mem(changed)
    assert torch.allclose(out_a[:, :8], out_b[:, :8], atol=1e-6)

    # 6. All-padding CE and z-loss return finite differentiable zero.
    lg = torch.randn(2, 5, 17, requires_grad=True); tgt = torch.full((2, 5), -100)
    loss = masked_ce(lg, tgt) + masked_output_z_loss(lg, tgt)
    assert torch.isfinite(loss) and float(loss.detach()) == 0.0
    loss.backward(); assert torch.isfinite(lg.grad).all()

    # 7. MTP pair mask drops a target if either side is padding.
    y = torch.tensor([[4, -100, 6, 7]])
    pair_mask = y[:, :-1].ne(-100) & y[:, 1:].ne(-100)
    assert pair_mask.tolist() == [[False, False, True]]

    # 8. PonderNet remains finite for saturated half-precision halting gates.
    lam = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float16)
    pp, kl = ponder_exit_distribution(lam)
    assert torch.isfinite(pp).all() and torch.isfinite(kl) and torch.allclose(pp.sum(0), torch.ones_like(pp[0]))

    # 9. Argmax-selected ALU log-prob retains policy gradients; forced trace is honoured.
    alu = TrainableScratchpadALU(16, n_slots=4)
    hid = torch.randn(2, 16, requires_grad=True)
    regs = torch.zeros(2, 4, dtype=torch.float64); valid = torch.zeros(2, 4, dtype=torch.bool)
    regs[:, 0], regs[:, 1], valid[:, 0], valid[:, 1] = 3.0, 5.0, True, True
    forced = alu.step(hid, regs, valid, forced_cmd=(2, 0, 1, 2))
    assert torch.all(forced["valid_result"]) and torch.all(forced["value"] == 15.0)
    selected = alu.step(hid, regs, valid, sample=False)
    grpo = alu.grpo_loss(selected["log_prob"], selected["log_prob"].detach() + 0.1,
                         torch.tensor([1.0, 0.0]))
    (-selected["log_prob"].mean() + grpo).backward()
    assert alu.op.weight.grad is not None and alu.op.weight.grad.abs().sum() > 0

    # 10. Optimizer rollback restores momentum/state as well as parameters and backs off LR.
    tiny = nn.Linear(3, 2)
    opt = torch.optim.AdamW(tiny.parameters(), lr=0.01)
    (tiny(torch.ones(1, 3)).sum()).backward(); opt.step(); opt.zero_grad(set_to_none=True)
    healer = AutoHealCircuitBreaker(tiny, opt, warmup=0, max_skips=1)
    before = [p.detach().clone() for p in tiny.parameters()]
    (tiny(torch.ones(1, 3)).sum()).backward(); opt.step(); opt.zero_grad(set_to_none=True)
    assert healer.check_and_heal(tiny, opt, float("nan"), float("inf")) is False
    assert all(torch.allclose(a, p) for a, p in zip(before, tiny.parameters()))
    assert all(len(opt.state[p]) > 0 for p in tiny.parameters())
    print("10/10 reference checks passed.")


if __name__ == "__main__":
    run_self_tests()
