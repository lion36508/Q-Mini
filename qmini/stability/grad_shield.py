"""Task-first gradient protection, update trust regions, and loss circuit breaker."""
from __future__ import annotations

import copy
import math
from typing import Iterable, Mapping

import torch
from torch import nn


def _flat_gradients(
    gradients: tuple[torch.Tensor | None, ...],
    parameters: list[nn.Parameter],
) -> torch.Tensor:
    pieces = []
    for grad, parameter in zip(gradients, parameters):
        if grad is None:
            pieces.append(torch.zeros_like(parameter, dtype=torch.float32).reshape(-1))
        else:
            pieces.append(grad.detach().float().reshape(-1))
    if not pieces:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(pieces, dim=0)


class TaskFirstGradShield:
    """Asymmetric PCGrad: auxiliaries may help the main task but not fight it.

    Usage:
        diagnostics = shield.apply(model.parameters(), ce_loss, {
            "mtp": mtp_loss, "kl": kl_loss, "regularizer": regularizer,
        })
    The method computes gradients with autograd.grad and writes the protected
    aggregate into each participating parameter's .grad. Call optimizer.step()
    afterwards; do not call loss.backward() again for the same graph.
    """

    def __init__(self, max_aux_ratio: float = 0.35, eps: float = 1e-8) -> None:
        if max_aux_ratio < 0 or eps <= 0:
            raise ValueError("max_aux_ratio must be non-negative and eps positive.")
        self.max_aux_ratio = float(max_aux_ratio)
        self.eps = float(eps)

    def apply(
        self,
        parameters: Iterable[nn.Parameter],
        main_loss: torch.Tensor,
        auxiliary_losses: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, float | int]:
        params = [
            p for p in parameters
            if isinstance(p, nn.Parameter) and p.requires_grad
        ]
        if not params:
            raise ValueError("TaskFirstGradShield received no trainable parameters.")
        if not isinstance(main_loss, torch.Tensor) or main_loss.numel() != 1:
            raise ValueError("main_loss must be a scalar tensor.")
        if not main_loss.requires_grad:
            raise ValueError("main_loss must require gradients.")

        aux_items = [
            (name, loss) for name, loss in (auxiliary_losses or {}).items()
            if isinstance(loss, torch.Tensor) and loss.requires_grad
        ]
        main_grads = torch.autograd.grad(
            main_loss, params,
            retain_graph=bool(aux_items),
            allow_unused=True,
            create_graph=False,
        )
        g_main = _flat_gradients(main_grads, params)
        main_norm = torch.linalg.vector_norm(g_main)
        projected_sum = torch.zeros_like(g_main)
        raw_sum = torch.zeros_like(g_main)
        conflicts = 0

        for index, (_, auxiliary_loss) in enumerate(aux_items):
            if auxiliary_loss.numel() != 1:
                raise ValueError("Each auxiliary loss must be a scalar tensor.")
            grads = torch.autograd.grad(
                auxiliary_loss,
                params,
                retain_graph=index < len(aux_items) - 1,
                allow_unused=True,
                create_graph=False,
            )
            g_aux = _flat_gradients(grads, params)
            raw_sum = raw_sum + g_aux
            dot = torch.dot(g_aux, g_main)
            if bool(dot < 0):
                conflicts += 1
                g_aux = g_aux - (
                    dot / (torch.dot(g_main, g_main) + self.eps)
                ) * g_main
            projected_sum = projected_sum + g_aux

        raw_norm = torch.linalg.vector_norm(raw_sum)
        projected_norm = torch.linalg.vector_norm(projected_sum)
        cap = self.max_aux_ratio * main_norm
        if bool(projected_norm > cap):
            projected_sum = projected_sum * (
                cap / (projected_norm + self.eps)
            )
        capped_norm = torch.linalg.vector_norm(projected_sum)
        final = g_main + projected_sum

        offset = 0
        for parameter in params:
            count = parameter.numel()
            grad_piece = final[offset:offset + count].reshape_as(parameter)
            parameter.grad = grad_piece.to(
                device=parameter.device, dtype=parameter.dtype
            ).clone()
            offset += count

        return {
            "main_norm": float(main_norm.detach().cpu()),
            "aux_norm_raw": float(raw_norm.detach().cpu()),
            "aux_norm_capped": float(capped_norm.detach().cpu()),
            "n_conflicts": conflicts,
        }

    __call__ = apply


def trust_region_clip_update(
    weight: torch.Tensor,
    delta_w: torch.Tensor,
    max_rel_step: float = 0.05,
    min_ref_norm: float = 1e-2,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Clip an optimizer update by its relative Frobenius norm."""
    if weight.shape != delta_w.shape:
        raise ValueError("weight and delta_w must have identical shapes.")
    if max_rel_step < 0 or min_ref_norm <= 0 or eps <= 0:
        raise ValueError("Invalid trust-region parameters.")
    weight_norm = torch.sqrt(weight.float().square().sum())
    delta_norm = torch.sqrt(delta_w.float().square().sum())
    reference_norm = torch.maximum(
        weight_norm,
        torch.tensor(float(min_ref_norm), device=weight.device, dtype=torch.float32),
    )
    limit = float(max_rel_step) * reference_norm
    scale = torch.clamp(
        limit / (delta_norm + float(eps)),
        max=1.0,
    )
    return (delta_w.float() * scale).to(dtype=delta_w.dtype)


class LossSpikeCircuitBreaker:
    """Reject non-finite/spiking optimizer steps and request LR backoff.

    The breaker reports when a caller must restore its last healthy model/
    optimizer checkpoint. It intentionally does not silently mutate optimizer
    state or hide failed updates.
    """

    def __init__(
        self,
        ema_decay: float = 0.98,
        z_thresh: float = 5.0,
        warmup_steps: int = 50,
        max_consec_skips: int = 5,
        lr_backoff: float = 0.5,
    ) -> None:
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0,1).")
        if z_thresh <= 0 or warmup_steps < 0 or max_consec_skips < 1:
            raise ValueError("Invalid spike detector thresholds.")
        if not 0.0 < lr_backoff <= 1.0:
            raise ValueError("lr_backoff must be in (0,1].")
        self.ema_decay = float(ema_decay)
        self.z_thresh = float(z_thresh)
        self.warmup_steps = int(warmup_steps)
        self.max_consec_skips = int(max_consec_skips)
        self.lr_backoff = float(lr_backoff)
        self.mean = torch.zeros((), dtype=torch.float32)
        self.variance = torch.zeros((), dtype=torch.float32)
        self.healthy_steps = 0
        self.consec_skips = 0
        self.needs_restore = False
        self._healthy_model_state: dict[str, torch.Tensor] | None = None
        self._healthy_optimizer_state: dict | None = None

    @property
    def mu_L(self) -> float:
        return float(self.mean.item())

    @property
    def var_L(self) -> float:
        return float(self.variance.item())

    def check_step(
        self,
        loss_val: float | torch.Tensor,
        grad_norm: float | torch.Tensor,
    ) -> dict[str, bool | str | float]:
        loss = float(loss_val.detach().float().cpu()) if isinstance(loss_val, torch.Tensor) else float(loss_val)
        grad = float(grad_norm.detach().float().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)

        reason = "accepted"
        reject = False
        if not math.isfinite(loss):
            reject, reason = True, "non_finite_loss"
        elif not math.isfinite(grad):
            reject, reason = True, "non_finite_grad_norm"
        elif self.healthy_steps > 0 and self.healthy_steps >= self.warmup_steps:
            loss_tensor = torch.tensor(loss, dtype=torch.float32)
            z_score = float(
                ((loss_tensor - self.mean) / torch.sqrt(self.variance + 1e-6)).item()
            )
            if z_score > self.z_thresh:
                reject, reason = True, f"loss_spike_z={z_score:.3f}"

        if reject:
            self.consec_skips += 1
            self.needs_restore = True
            lr_mult = self.lr_backoff if self.consec_skips >= self.max_consec_skips else 1.0
            return {
                "accept": False,
                "reason": reason,
                "lr_mult": lr_mult,
                "consec_skips": self.consec_skips,
                "needs_restore": True,
            }

        # Exponential mean/variance update from a known-healthy scalar.
        loss_tensor = torch.tensor(loss, dtype=torch.float32)
        if self.healthy_steps == 0:
            self.mean.copy_(loss_tensor)
            self.variance.zero_()
        else:
            delta = loss_tensor - self.mean
            next_mean = self.mean + (1.0 - self.ema_decay) * delta
            next_variance = (
                self.ema_decay * self.variance
                + (1.0 - self.ema_decay) * delta * (loss_tensor - next_mean)
            )
            self.mean.copy_(next_mean)
            self.variance.copy_(next_variance.clamp_min(0.0))
        self.healthy_steps += 1
        self.consec_skips = 0
        self.needs_restore = False
        return {
            "accept": True,
            "reason": "accepted",
            "lr_mult": 1.0,
            "consec_skips": 0,
            "needs_restore": False,
        }

    def record_healthy_state(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Save a CPU copy after an accepted step for later rollback."""
        self._healthy_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        self._healthy_optimizer_state = (
            copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
        )

    def restore_healthy_state(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Restore the most recently recorded healthy model/optimizer state."""
        if self._healthy_model_state is None:
            return False
        model.load_state_dict(self._healthy_model_state)
        if optimizer is not None and self._healthy_optimizer_state is not None:
            optimizer.load_state_dict(copy.deepcopy(self._healthy_optimizer_state))
        self.needs_restore = False
        return True
