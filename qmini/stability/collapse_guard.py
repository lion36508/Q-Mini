"""Representation-collapse penalties, dormant-unit revival, and curriculum gates."""
from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def vicreg_anti_collapse_loss(
    hidden: torch.Tensor,
    gamma_var: float = 1.0,
    lam_var: float = 1.0,
    lam_cov: float = 0.04,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg-style variance floor plus off-diagonal covariance penalty."""
    if hidden.ndim < 2:
        raise ValueError("hidden must have at least [N,D] dimensions.")
    if gamma_var < 0 or lam_var < 0 or lam_cov < 0 or eps <= 0:
        raise ValueError("Invalid VICReg coefficients.")
    h = hidden.float().reshape(-1, hidden.shape[-1])
    n, dim = h.shape
    if n < 2 or dim < 1:
        raise ValueError("VICReg requires at least two samples and one feature.")
    centered = h - h.mean(dim=0, keepdim=True)
    variance = centered.square().mean(dim=0)
    std = torch.sqrt(variance + float(eps))
    variance_loss = F.relu(float(gamma_var) - std).mean()

    covariance = centered.transpose(0, 1).matmul(centered) / float(n - 1)
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = off_diagonal.square().sum() / float(dim)
    return float(lam_var) * variance_loss + float(lam_cov) * covariance_loss


class DormantNeuronReviver(nn.Module):
    """Track channel activity and safely reinitialize permanently dormant units.

    The incoming row is reawakened while the matching outgoing column is set to
    exact zero, so the network's current output is unchanged when the channel
    was genuinely dormant. Caller should reset optimizer moments for the
    returned indices before continuing training when using Adam-like optimizers.
    """

    def __init__(
        self,
        d_hidden: int,
        ema_decay: float = 0.99,
        dead_thresh: float = 1e-3,
        revive_scale: float = 0.05,
    ) -> None:
        super().__init__()
        if d_hidden < 1 or not 0.0 <= ema_decay < 1.0:
            raise ValueError("Invalid hidden width or EMA decay.")
        if dead_thresh <= 0 or revive_scale <= 0:
            raise ValueError("dead_thresh and revive_scale must be positive.")
        self.d_hidden = int(d_hidden)
        self.ema_decay = float(ema_decay)
        self.dead_thresh = float(dead_thresh)
        self.revive_scale = float(revive_scale)
        self.register_buffer("a_ema", torch.zeros(d_hidden, dtype=torch.float32))
        self.register_buffer("has_observations", torch.tensor(False, dtype=torch.bool))
        self.register_buffer(
            "last_revived_indices", torch.empty(0, dtype=torch.long), persistent=False
        )

    @torch.no_grad()
    def update_stats(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.ndim < 2 or activations.shape[-1] != self.d_hidden:
            raise ValueError("activations must end in d_hidden.")
        reduce_dims = tuple(range(activations.ndim - 1))
        batch_activity = activations.detach().float().abs().mean(dim=reduce_dims)
        if not bool(torch.isfinite(batch_activity).all()):
            raise ValueError("activations contain NaN or Inf.")
        batch_activity = batch_activity.to(device=self.a_ema.device)
        self.a_ema.mul_(self.ema_decay).add_(
            batch_activity, alpha=1.0 - self.ema_decay
        )
        self.has_observations.fill_(True)
        return self.a_ema.detach().clone()

    @torch.no_grad()
    def revive_if_needed(
        self,
        w_in: torch.Tensor,
        w_out: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> int:
        if w_in.ndim != 2 or w_out.ndim != 2:
            raise ValueError("w_in and w_out must be rank-2 weight matrices.")
        if w_in.shape[0] != self.d_hidden or w_out.shape[1] != self.d_hidden:
            raise ValueError("Weight matrix hidden dimensions do not match d_hidden.")
        if not bool(self.has_observations):
            self.last_revived_indices = torch.empty(
                0, device=self.a_ema.device, dtype=torch.long
            )
            return 0
        dead_indices = torch.nonzero(
            self.a_ema < self.dead_thresh, as_tuple=False
        ).flatten()
        if dead_indices.numel() == 0:
            self.last_revived_indices = dead_indices.detach().clone()
            return 0
        self.last_revived_indices = dead_indices.detach().clone()

        weight_std = w_in.detach().float().std(unbiased=False)
        scale = self.revive_scale * torch.clamp(weight_std, min=1e-8)
        noise = torch.randn(
            (dead_indices.numel(), w_in.shape[1]),
            device=w_in.device,
            dtype=torch.float32,
            generator=generator,
        ) * scale.to(device=w_in.device)
        w_in.index_copy_(
            0,
            dead_indices.to(w_in.device),
            noise.to(dtype=w_in.dtype),
        )
        # This makes the revived hidden feature's immediate contribution zero.
        w_out.index_fill_(1, dead_indices.to(w_out.device), 0.0)
        self.a_ema.index_fill_(
            0,
            dead_indices.to(self.a_ema.device),
            self.dead_thresh * 10.0,
        )
        return int(dead_indices.numel())


class LossGatedCurriculum:
    """Advance architectural complexity only after the observed loss is stable.

    Stages are dictionaries with fields:
      alpha_quant, max_loops, target_sparsity, cognitive_gate_scale,
      loss_threshold, max_steps.
    """

    DEFAULT_STAGES: tuple[dict[str, float | int], ...] = (
        {
            "alpha_quant": 0.20, "max_loops": 1, "target_sparsity": 0.00,
            "cognitive_gate_scale": 0.00, "loss_threshold": 3.5,
            "max_steps": 2000,
        },
        {
            "alpha_quant": 0.50, "max_loops": 2, "target_sparsity": 0.40,
            "cognitive_gate_scale": 0.35, "loss_threshold": 2.5,
            "max_steps": 3000,
        },
        {
            "alpha_quant": 0.85, "max_loops": 4, "target_sparsity": 0.70,
            "cognitive_gate_scale": 0.75, "loss_threshold": 1.8,
            "max_steps": 5000,
        },
        {
            "alpha_quant": 1.00, "max_loops": 8, "target_sparsity": 0.75,
            "cognitive_gate_scale": 1.00, "loss_threshold": -1.0,
            "max_steps": 1000000000,
        },
    )

    def __init__(
        self,
        stages: Sequence[dict[str, Any]] | None = None,
        ema_decay: float = 0.95,
    ) -> None:
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0,1).")
        chosen = list(stages) if stages is not None else [
            dict(stage) for stage in self.DEFAULT_STAGES
        ]
        if not chosen:
            raise ValueError("At least one curriculum stage is required.")
        required = {
            "alpha_quant", "max_loops", "target_sparsity",
            "cognitive_gate_scale", "loss_threshold", "max_steps",
        }
        for index, stage in enumerate(chosen):
            missing = required - set(stage)
            if missing:
                raise ValueError(
                    f"Stage {index} is missing fields: {', '.join(sorted(missing))}"
                )
            if int(stage["max_loops"]) < 1 or int(stage["max_steps"]) < 1:
                raise ValueError("max_loops and max_steps must be positive.")
            if not 0 <= float(stage["target_sparsity"]) < 1:
                raise ValueError("target_sparsity must be in [0,1).")
            if not 0 <= float(stage["alpha_quant"]) <= 1:
                raise ValueError("alpha_quant must be in [0,1].")
            if not 0 <= float(stage["cognitive_gate_scale"]) <= 1:
                raise ValueError("cognitive_gate_scale must be in [0,1].")
        self.stages = chosen
        self.ema_decay = float(ema_decay)
        self.stage = 0
        self.stage_steps = 0
        self.loss_ema: torch.Tensor | None = None

    def current_schedule(self) -> dict[str, float | int]:
        stage = self.stages[self.stage]
        return {
            "alpha_quant": float(stage["alpha_quant"]),
            "max_loops": int(stage["max_loops"]),
            "target_sparsity": float(stage["target_sparsity"]),
            "cognitive_gate_scale": float(stage["cognitive_gate_scale"]),
            "stage": self.stage,
        }

    def update(self, loss: float | torch.Tensor) -> dict[str, float | int]:
        value = (
            float(loss.detach().float().cpu())
            if isinstance(loss, torch.Tensor) else float(loss)
        )
        self.stage_steps += 1
        loss_tensor = torch.tensor(value, dtype=torch.float32)
        if bool(torch.isfinite(loss_tensor)):
            if self.loss_ema is None:
                self.loss_ema = loss_tensor
            else:
                self.loss_ema = (
                    self.ema_decay * self.loss_ema
                    + (1.0 - self.ema_decay) * loss_tensor
                )

        if self.stage < len(self.stages) - 1:
            current = self.stages[self.stage]
            below_threshold = (
                self.loss_ema is not None
                and float(self.loss_ema.item()) <= float(current["loss_threshold"])
            )
            reached_safety_limit = self.stage_steps >= int(current["max_steps"])
            if below_threshold or reached_safety_limit:
                self.stage += 1
                self.stage_steps = 0
        return self.current_schedule()

    __call__ = update
