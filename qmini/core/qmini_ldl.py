"""Q-Mini-LDL model assembly and opt-in scale presets.

The assembler is intentionally isolated under qmini.core: it does not modify
or replace the repository's established Q2-v2 QMiniMoE implementation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import torch
from torch import nn
import torch.nn.functional as F

from .hyper_connect import (
    ManifoldHyperConnections,
    StreamCollapse,
    StreamExpand,
    apply_linear,
    make_linear,
    make_norm,
)
from .silent_loop import SilentThinkingEngine
from .sparse_ffn import SinkhornSharedRoutedMoE


@runtime_checkable
class MemoryBlockProtocol(Protocol):
    """Structural contract required by an interchangeable recurrent memory."""

    def forward(
        self, x: torch.Tensor, alpha: object = 1.0, state: Any = None
    ) -> tuple[torch.Tensor, Any]: ...

    def requery_frozen(
        self, query_hidden: torch.Tensor, state: Any, alpha: object = 1.0
    ) -> torch.Tensor: ...


@dataclass
class QMiniLDLConfig:
    vocab_size: int = 4096
    d_model: int = 160
    n_heads: int = 4
    n_streams: int = 4
    l_prelude: int = 1
    l_core: int = 2
    l_coda: int = 1
    d_shared: int = 448
    d_expert: int = 448
    n_routed: int = 0
    top_k: int = 2
    max_loops: int = 8
    mtp_depth: int = 1
    ffn_sparsity: float = 0.70
    tbptt_k: int = 4
    dropout: float = 0.0
    mtp_loss_weight: float = 0.3
    rms_norm_eps: float = 1e-5

    def validate(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        integer_fields = (
            "vocab_size", "d_model", "n_heads", "n_streams",
            "l_prelude", "l_core", "l_coda", "d_shared", "d_expert",
            "max_loops", "mtp_depth", "tbptt_k",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if isinstance(self.n_routed, bool) or not isinstance(self.n_routed, int) or self.n_routed < 0:
            raise ValueError("n_routed must be a non-negative integer.")
        if self.n_routed and not 1 <= self.top_k <= self.n_routed:
            raise ValueError("top_k must be in [1, n_routed].")
        if not self.n_routed and self.top_k < 1:
            raise ValueError("top_k must be positive.")
        scalar_values = (self.ffn_sparsity, self.dropout, self.mtp_loss_weight, self.rms_norm_eps)
        if not all(math.isfinite(float(value)) for value in scalar_values):
            raise ValueError("Floating-point config values must be finite.")
        if not 0.0 <= self.ffn_sparsity < 1.0:
            raise ValueError("ffn_sparsity must be in [0,1).")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.mtp_loss_weight < 0 or self.rms_norm_eps <= 0:
            raise ValueError("Invalid MTP loss weight or normalization epsilon.")

    @classmethod
    def nano_2m(cls, **overrides: Any) -> "QMiniLDLConfig":
        return cls._preset(
            dict(vocab_size=4096, d_model=160, n_heads=4, n_streams=4,
                 l_prelude=1, l_core=2, l_coda=1, d_shared=448,
                 d_expert=448, n_routed=0, max_loops=8, mtp_depth=1),
            overrides,
        )

    @classmethod
    def nano_10m(cls, **overrides: Any) -> "QMiniLDLConfig":
        return cls._preset(
            dict(vocab_size=8192, d_model=256, n_heads=4, n_streams=4,
                 l_prelude=1, l_core=4, l_coda=1, d_shared=640,
                 d_expert=640, n_routed=0, max_loops=12, mtp_depth=1),
            overrides,
        )

    @classmethod
    def edge_35m(cls, **overrides: Any) -> "QMiniLDLConfig":
        return cls._preset(
            dict(vocab_size=16384, d_model=384, n_heads=6, n_streams=4,
                 l_prelude=2, l_core=4, l_coda=2, d_shared=768,
                 d_expert=384, n_routed=4, top_k=2, max_loops=12, mtp_depth=1),
            overrides,
        )

    @classmethod
    def core_400m(cls, **overrides: Any) -> "QMiniLDLConfig":
        return cls._preset(
            dict(vocab_size=32768, d_model=1024, n_heads=16, n_streams=4,
                 l_prelude=2, l_core=8, l_coda=2, d_shared=2048,
                 d_expert=1024, n_routed=8, top_k=2, max_loops=16, mtp_depth=1),
            overrides,
        )

    @classmethod
    def _preset(
        cls, values: dict[str, Any], overrides: dict[str, Any]
    ) -> "QMiniLDLConfig":
        values.update(overrides)
        config = cls(**values)
        config.validate()
        return config


class _DefaultDeltaMemory(nn.Module):
    """Small multi-head 2-D gated delta-rule fallback.

    State shape is [B,H,Dh,Dh]. It is a local compatibility implementation,
    not the complete ZAME-6 banked/episodic/induction memory. PR-2 can replace
    it through memory_factory without modifying this package.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        linear_cls: type[nn.Module] | None = None,
        norm_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = make_norm(d_model, norm_cls)
        self.query = make_linear(d_model, d_model, linear_cls)
        self.key = make_linear(d_model, d_model, linear_cls)
        self.value = make_linear(d_model, d_model, linear_cls)
        self.beta = make_linear(d_model, n_heads, linear_cls)
        self.output = make_linear(d_model, d_model, linear_cls)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], x.shape[1], self.n_heads, self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        alpha: object = 1.0,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("DeltaMemory input must be [B,T,d_model].")
        batch, length, _ = x.shape
        q = self._heads(apply_linear(self.query, self.norm(x), alpha)).float()
        k = self._heads(apply_linear(self.key, self.norm(x), alpha)).float()
        v = self._heads(apply_linear(self.value, self.norm(x), alpha)).float()
        beta = torch.sigmoid(apply_linear(self.beta, self.norm(x), alpha).float())
        if state is None:
            memory_state = torch.zeros(
                batch, self.n_heads, self.head_dim, self.head_dim,
                device=x.device, dtype=torch.float32,
            )
        else:
            expected = (batch, self.n_heads, self.head_dim, self.head_dim)
            if tuple(state.shape) != expected:
                raise ValueError(f"DeltaMemory state must have shape {expected}.")
            memory_state = state.float()
        outputs: list[torch.Tensor] = []
        for position in range(length):
            key = F.normalize(k[:, position], p=2, dim=-1, eps=1e-6)
            query = F.normalize(q[:, position], p=2, dim=-1, eps=1e-6)
            value = v[:, position]
            prediction = torch.matmul(memory_state, key.unsqueeze(-1)).squeeze(-1)
            error = value - prediction
            rate = beta[:, position].unsqueeze(-1)
            memory_state = memory_state + rate.unsqueeze(-1) * (
                error.unsqueeze(-1) * key.unsqueeze(-2)
            )
            retrieved = torch.matmul(memory_state, query.unsqueeze(-1)).squeeze(-1)
            outputs.append(retrieved)
        result = torch.stack(outputs, dim=1).reshape(batch, length, self.d_model)
        return apply_linear(self.output, result.to(x.dtype), alpha), memory_state

    def requery_frozen(
        self,
        query_hidden: torch.Tensor,
        state: torch.Tensor,
        alpha: object = 1.0,
    ) -> torch.Tensor:
        if query_hidden.ndim != 3 or query_hidden.shape[-1] != self.d_model:
            raise ValueError("Frozen query must be [B,T,d_model].")
        q = self._heads(
            apply_linear(self.query, self.norm(query_hidden), alpha)
        ).float()
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        if state.shape[0] != q.shape[0]:
            raise ValueError("Frozen memory state batch does not match the query.")
        retrieved = torch.einsum("bhij,bthj->bthi", state.float(), q)
        return apply_linear(
            self.output,
            retrieved.reshape(*query_hidden.shape[:2], self.d_model).to(query_hidden.dtype),
            alpha,
        )


def _make_memory(
    factory: Callable[..., nn.Module] | None,
    d_model: int,
    n_heads: int,
    linear_cls: type[nn.Module] | None,
    norm_cls: type[nn.Module] | None,
) -> nn.Module:
    if factory is None:
        try:
            from qmini.memory.zame import ZAMEMemory  # type: ignore
            factory = ZAMEMemory
        except (ImportError, AttributeError):
            try:
                from qmini.memory import ZAMEMemory  # type: ignore
                factory = ZAMEMemory
            except (ImportError, AttributeError):
                return _DefaultDeltaMemory(d_model, n_heads, linear_cls, norm_cls)
    try:
        module = factory(d_model, n_heads, linear_cls, norm_cls)
    except TypeError:
        module = factory(
            d_model=d_model, n_heads=n_heads,
            linear_cls=linear_cls, norm_cls=norm_cls,
        )
    if not isinstance(module, nn.Module):
        raise TypeError("memory_factory must return a torch.nn.Module.")
    if not callable(getattr(module, "requery_frozen", None)):
        raise TypeError("Memory provider must implement requery_frozen(query, state, alpha=...).")
    return module


class QMiniLDLBlock(nn.Module):
    """Memory mixer and sparse FFN, each wrapped by four-stream mHC."""

    def __init__(
        self,
        config: QMiniLDLConfig,
        *,
        linear_cls: type[nn.Module] | None = None,
        norm_cls: type[nn.Module] | None = None,
        memory_factory: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.memory = _make_memory(
            memory_factory, config.d_model, config.n_heads, linear_cls, norm_cls
        )
        self.memory_mhc = ManifoldHyperConnections(
            config.d_model, config.n_streams, linear_cls, norm_cls
        )
        self.ffn_mhc = ManifoldHyperConnections(
            config.d_model, config.n_streams, linear_cls, norm_cls
        )
        self.ffn = SinkhornSharedRoutedMoE(
            config.d_model,
            config.d_shared,
            config.d_expert,
            n_routed=config.n_routed,
            top_k=config.top_k,
            sparsity=config.ffn_sparsity,
            linear_cls=linear_cls,
            norm_cls=norm_cls,
        )
        self.last_ffn_sparsity = 0.0

    def forward(
        self,
        streams: torch.Tensor,
        alpha: object = 1.0,
        state: Any = None,
    ) -> tuple[torch.Tensor, Any]:
        next_state: Any = state

        def memory_sublayer(hidden: torch.Tensor) -> torch.Tensor:
            nonlocal next_state
            output, next_state = self.memory(hidden, alpha=alpha, state=state)
            return output

        streams = self.memory_mhc(streams, memory_sublayer, alpha)
        streams = self.ffn_mhc(
            streams, lambda hidden: self.ffn(hidden, alpha), alpha
        )
        self.last_ffn_sparsity = float(self.ffn.last_sparsity)
        return streams, next_state


class QMiniLDL(nn.Module):
    """Prelude → recurrent cognitive core → Coda → tied language-model head."""

    def __init__(
        self,
        cfg: QMiniLDLConfig,
        linear_cls: type[nn.Module] | None = None,
        norm_cls: type[nn.Module] | None = None,
        memory_factory: Callable[..., nn.Module] | None = None,
        copy_gate_module: nn.Module | None = None,
        alu_callback: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.tok_emb.weight._is_embedding = True  # type: ignore[attr-defined]
        self.prelude_norms = nn.ModuleList([
            make_norm(cfg.d_model, norm_cls, eps=cfg.rms_norm_eps)
            for _ in range(cfg.l_prelude)
        ])
        self.prelude_layers = nn.ModuleList([
            make_linear(cfg.d_model, cfg.d_model, linear_cls)
            for _ in range(cfg.l_prelude)
        ])
        self.stream_expand = StreamExpand(cfg.n_streams)
        self.core_blocks = nn.ModuleList([
            QMiniLDLBlock(
                cfg,
                linear_cls=linear_cls,
                norm_cls=norm_cls,
                memory_factory=memory_factory,
            )
            for _ in range(cfg.l_core)
        ])
        self.stream_collapse = StreamCollapse(
            cfg.d_model, cfg.n_streams, linear_cls
        )
        self.silent_loop = SilentThinkingEngine(
            cfg.d_model,
            max_loops=cfg.max_loops,
            tbptt_k=cfg.tbptt_k,
            linear_cls=linear_cls,
            norm_cls=norm_cls,
            alu_callback=alu_callback,
        )
        self.coda_norms = nn.ModuleList([
            make_norm(cfg.d_model, norm_cls, eps=cfg.rms_norm_eps)
            for _ in range(cfg.l_coda)
        ])
        self.coda_layers = nn.ModuleList([
            make_linear(cfg.d_model, cfg.d_model, linear_cls)
            for _ in range(cfg.l_coda)
        ])
        self.final_norm = make_norm(cfg.d_model, norm_cls, eps=cfg.rms_norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.lm_head = None  # output projection is tied to tok_emb.weight
        self.mtp_input = make_linear(2 * cfg.d_model, cfg.d_model, linear_cls)
        self.mtp_layers = nn.ModuleList([
            make_linear(cfg.d_model, cfg.d_model, linear_cls)
            for _ in range(cfg.mtp_depth)
        ])
        self.copy_gate_module = copy_gate_module

    def _coda(self, hidden: torch.Tensor, alpha: object) -> torch.Tensor:
        for norm, layer in zip(self.coda_norms, self.coda_layers):
            hidden = hidden + self.dropout(apply_linear(layer, F.silu(norm(hidden)), alpha))
        return self.final_norm(hidden)

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.tok_emb.weight)

    def _apply_copy_gate(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.copy_gate_module is None:
            return logits
        result = self.copy_gate_module(hidden, logits)
        if isinstance(result, dict):
            copy_probs = result.get("copy_probs")
            gate = result.get("gate")
        elif isinstance(result, (tuple, list)) and len(result) == 2:
            copy_probs, gate = result
        else:
            raise TypeError(
                "copy_gate_module must return (copy_probs, gate) or a matching dict."
            )
        if not isinstance(copy_probs, torch.Tensor) or not isinstance(gate, torch.Tensor):
            raise TypeError("copy probabilities and gate must be tensors.")
        core_probs = torch.softmax(logits.float(), dim=-1)
        if copy_probs.shape != core_probs.shape:
            raise ValueError("copy_probs must have the same shape as vocabulary probabilities.")
        copy_probs = copy_probs.float()
        if not bool(torch.isfinite(copy_probs).all()) or bool((copy_probs < 0).any()):
            raise ValueError("copy_probs must contain only finite, non-negative probabilities.")
        copy_mass = copy_probs.sum(dim=-1, keepdim=True)
        if bool((copy_mass <= 0).any()):
            raise ValueError("Each copy_probs row must have positive probability mass.")
        copy_probs = copy_probs / copy_mass
        if gate.shape == logits.shape[:-1]:
            gate = gate.unsqueeze(-1)
        if gate.shape != (*logits.shape[:-1], 1):
            raise ValueError("copy gate must have shape [B,T] or [B,T,1].")
        gate = gate.float()
        if not bool(torch.isfinite(gate).all()):
            raise ValueError("copy gate must contain only finite values.")
        gate = gate.clamp(0.0, 1.0)
        final_probs = (1.0 - gate) * core_probs + gate * copy_probs
        final_probs = final_probs / final_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.log(final_probs.clamp_min(1e-9)).to(logits.dtype)

    def _mtp_loss(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        alpha: object,
    ) -> torch.Tensor:
        if hidden.shape[1] < 3:
            return hidden.new_zeros((), dtype=torch.float32)
        next_embedding = self.tok_emb(input_ids[:, 1:-1])
        pair = torch.cat((hidden[:, :-2], next_embedding), dim=-1)
        mtp_hidden = F.silu(apply_linear(self.mtp_input, pair, alpha))
        for layer in self.mtp_layers:
            mtp_hidden = mtp_hidden + F.silu(apply_linear(layer, mtp_hidden, alpha))
        mtp_logits = self._logits(self.final_norm(mtp_hidden))
        mtp_targets = targets[:, 2:]
        flat_targets = mtp_targets.reshape(-1).long()
        valid = flat_targets.ne(-100)
        if not bool(valid.any()):
            return mtp_logits.new_zeros((), dtype=torch.float32)
        per_token = F.cross_entropy(
            mtp_logits.reshape(-1, self.config.vocab_size),
            flat_targets,
            ignore_index=-100,
            reduction="none",
        )
        return per_token[valid].mean()

    def forward(
        self,
        input_ids: torch.Tensor,
        alpha: object = 1.0,
        targets: torch.Tensor | None = None,
        n_loops: int | None = None,
        states: list[Any] | None = None,
        detect_chaos: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor shaped [B,T].")
        if input_ids.shape[0] < 1:
            raise ValueError("input batch must not be empty.")
        if input_ids.shape[1] < 1:
            raise ValueError("input sequence must not be empty.")
        if int(input_ids.min()) < 0 or int(input_ids.max()) >= self.config.vocab_size:
            raise ValueError("input_ids contains a token outside the configured vocabulary.")
        targets_long = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same [B,T] shape as input_ids.")
            if targets.dtype not in (torch.int32, torch.int64):
                raise TypeError("targets must use torch.int32 or torch.int64 token IDs.")
            if targets.device != input_ids.device:
                raise ValueError("targets and input_ids must be on the same device.")
            targets_long = targets.long()
            valid_targets = targets_long.ne(-100)
            if bool(valid_targets.any()):
                selected_targets = targets_long[valid_targets]
                if int(selected_targets.min()) < 0 or int(selected_targets.max()) >= self.config.vocab_size:
                    raise ValueError("targets contains a token outside the configured vocabulary; only -100 may be ignored.")
        if states is not None and len(states) != len(self.core_blocks):
            raise ValueError(
                f"states must contain exactly {len(self.core_blocks)} core-memory entries."
            )

        hidden = self.tok_emb(input_ids)
        for norm, layer in zip(self.prelude_norms, self.prelude_layers):
            hidden = hidden + self.dropout(apply_linear(layer, F.silu(norm(hidden)), alpha))
        anchor = hidden
        streams = self.stream_expand(hidden)
        prior_memory_states: list[Any] = (
            list(states) if states is not None else [None] * len(self.core_blocks)
        )
        memory_states: list[Any] = []
        for block_index, block in enumerate(self.core_blocks):
            streams, next_state = block(
                streams, alpha=alpha, state=prior_memory_states[block_index]
            )
            memory_states.append(next_state)

        # Feed the learned multi-stream collapse back into the latent anchor;
        # otherwise the core FFN/memory residual path would be computed but unused.
        anchor = anchor + self.stream_collapse(streams, alpha=alpha)

        # Each provider currently returns only its final chunk state. Re-querying
        # that state for every token would leak later writes into earlier positions.
        # Causal memory reads are already present in streams/anchor; iterative
        # re-query stays disabled until prefix-state snapshots are implemented.
        silent = self.silent_loop(
            anchor,
            memory=None,
            memory_states=None,
            alpha=alpha,
            n_loops=n_loops,
            detect_chaos=detect_chaos,
            tbptt_k=self.config.tbptt_k,
        )
        loop_states: list[torch.Tensor] = silent["loop_states"]
        p_exit: torch.Tensor = silent["p_exit"]
        per_loop_hidden = [self._coda(state, alpha) for state in loop_states]
        per_loop_logits = [
            self._apply_copy_gate(state, self._logits(state))
            for state in per_loop_hidden
        ]
        stacked_logits = torch.stack(per_loop_logits, dim=-2)
        logits = torch.sum(stacked_logits * p_exit.unsqueeze(-1), dim=-2)
        final_hidden = torch.sum(
            torch.stack(per_loop_hidden, dim=-2) * p_exit.unsqueeze(-1), dim=-2
        )

        ce_loss = logits.new_zeros((), dtype=torch.float32)
        mtp_loss = logits.new_zeros((), dtype=torch.float32)
        kl_loss = silent["kl_loss"]
        total_loss = None
        if targets is not None:
            losses = []
            assert targets_long is not None
            valid_mask = targets_long.ne(-100)
            for loop_logits in per_loop_logits:
                per_token = F.cross_entropy(
                    loop_logits.reshape(-1, self.config.vocab_size),
                    targets_long.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(targets)
                losses.append(per_token)
            token_losses = torch.stack(losses, dim=-1)
            weighted_token_loss = (token_losses * p_exit).sum(dim=-1)
            ce_loss = weighted_token_loss[valid_mask].mean() if bool(valid_mask.any()) else weighted_token_loss.mean()
            mtp_loss = self._mtp_loss(final_hidden, input_ids, targets, alpha)
            oscillation_losses = []
            for module in self.modules():
                value = getattr(module, "oscillation_dampening_loss", None)
                if callable(value):
                    value = value()
                if isinstance(value, torch.Tensor):
                    oscillation_losses.append(value.float().mean())
            oscillation_loss = (
                torch.stack(oscillation_losses).sum()
                if oscillation_losses else ce_loss.new_zeros(())
            )
            total_loss = ce_loss + self.config.mtp_loss_weight * mtp_loss + kl_loss + oscillation_loss

        sparsities = [
            block.last_ffn_sparsity for block in self.core_blocks
        ]
        result: dict[str, Any] = {
            "logits": logits,
            "states": memory_states,
            "loss": total_loss,
            "ce_loss": ce_loss if targets is not None else None,
            "mtp_loss": mtp_loss if targets is not None else None,
            "kl_loss": kl_loss,
            "ctrl_probs": silent["ctrl_probs"],
            "mean_loops": silent["mean_loops"],
            "lyapunov_ftle": silent["lyapunov_ftle"],
            "confidence": silent["confidence"],
            "avg_ffn_sparsity": sum(sparsities) / max(1, len(sparsities)),
            "workspace_weights": silent["workspace_weights"],
        }
        if return_diagnostics:
            result["diagnostics"] = {
                "p_exit": p_exit,
                "steps_used": silent["steps_used"],
                "memory_states": memory_states,
                "expert_loads": [
                    block.ffn.last_expert_load for block in self.core_blocks
                ],
            }
        return result

    @staticmethod
    def lognormal_poisson_loops(
        mean_r: float = 4.0,
        sigma: float = 0.5,
        max_loops: int = 12,
    ) -> int:
        """Sample a bounded positive reasoning depth from a log-normal prior."""
        if mean_r <= 0 or sigma < 0 or max_loops < 1:
            raise ValueError("Invalid loop-distribution parameters.")
        sample = random.lognormvariate(math.log(mean_r), sigma)
        return max(1, min(int(max_loops), int(round(sample))))
