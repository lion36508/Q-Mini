"""Six-contract pre-flight auditor for causal language models."""
from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreFlightAuditor:
    """Run causal, numeric, gradient, representation, horizon, and eval checks.

    The auditor is intentionally model-agnostic: the only required interface
    is forward(input_ids) or forward(input_ids, targets=...). The model should
    already be placed on the requested device. Stateful modules may implement
    reset_stream_state(); it is called before independent replay passes.
    """

    CHECK_NAMES = (
        "check_causal_no_future_leak",
        "check_extreme_and_zero_numerical_safety",
        "check_full_gradient_health",
        "check_representation_rank_no_collapse",
        "check_long_horizon_state_boundedness",
        "check_deterministic_eval_reproducibility",
    )

    def __init__(
        self,
        model: nn.Module,
        vocab_size: int = 256,
        seq_len: int = 16,
        device: str | torch.device = "cpu",
    ) -> None:
        if vocab_size < 2 or seq_len < 4:
            raise ValueError("vocab_size must be >=2 and seq_len >=4.")
        self.model = model
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.device = torch.device(device)

    def _reset_stateful_modules(self) -> None:
        for module in self.model.modules():
            reset = getattr(module, "reset_stream_state", None)
            if callable(reset):
                reset()

    def _forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        self._reset_stateful_modules()
        if targets is None:
            output = self.model(input_ids)
        else:
            # Decide from the callable signature instead of catching TypeError:
            # an internal TypeError raised by model.forward is a real model bug
            # and must not be hidden by silently retrying a different call.
            try:
                signature = inspect.signature(self.model.forward)
                accepts_targets = (
                    "targets" in signature.parameters
                    or any(
                        parameter.kind == inspect.Parameter.VAR_KEYWORD
                        for parameter in signature.parameters.values()
                    )
                )
            except (TypeError, ValueError):
                accepts_targets = False
            output = (
                self.model(input_ids, targets=targets)
                if accepts_targets
                else self.model(input_ids)
            )

        if isinstance(output, torch.Tensor):
            logits = output
            extras: dict[str, Any] = {}
            loss = None
        elif isinstance(output, dict):
            logits = output.get("logits")
            loss = output.get("loss")
            extras = output
        else:
            raise TypeError("Model forward must return logits or a dict with 'logits'.")
        if not isinstance(logits, torch.Tensor):
            raise TypeError("Model output does not contain a logits tensor.")
        if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
            raise ValueError("logits must have shape [B,T,V] matching input_ids.")
        if loss is not None and not isinstance(loss, torch.Tensor):
            raise TypeError("Output loss must be a tensor when supplied.")
        if targets is not None and loss is None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
            )
        return logits, loss, extras

    def _random_tokens(self, batch: int = 2, length: int | None = None) -> torch.Tensor:
        n = self.seq_len if length is None else int(length)
        return torch.randint(
            0, self.vocab_size, (batch, n), device=self.device, dtype=torch.long
        )

    @staticmethod
    def _finite_tensor(value: torch.Tensor | None) -> bool:
        return value is None or bool(torch.isfinite(value).all())

    @staticmethod
    def _max_abs(value: torch.Tensor) -> float:
        if value.numel() == 0:
            return 0.0
        return float(value.detach().float().abs().max().cpu())

    def check_causal_no_future_leak(self) -> dict[str, Any]:
        ids = self._random_tokens()
        split = max(1, ids.shape[1] // 2)
        perturbed = ids.clone()
        perturbed[:, split:] = torch.randint(
            0, self.vocab_size, perturbed[:, split:].shape,
            device=self.device, dtype=torch.long,
        )
        with torch.no_grad():
            logits, _, _ = self._forward(ids)
            changed, _, _ = self._forward(perturbed)
        difference = self._max_abs(logits[:, :split] - changed[:, :split])
        return {
            "passed": difference < 1e-5,
            "max_prefix_logit_difference": difference,
            "prefix_length": split,
            "criterion": "< 1e-5",
        }

    def check_extreme_and_zero_numerical_safety(self) -> dict[str, Any]:
        zero_ids = torch.zeros((2, self.seq_len), device=self.device, dtype=torch.long)
        max_ids = torch.full_like(zero_ids, self.vocab_size - 1)
        metrics: dict[str, Any] = {
            "zero_ids_finite": True,
            "max_ids_finite": True,
            "extreme_embedding_finite": True,
            "embedding_scale_tested": False,
        }
        with torch.no_grad():
            zero_logits, zero_loss, _ = self._forward(zero_ids, zero_ids)
            metrics["zero_ids_finite"] = (
                self._finite_tensor(zero_logits) and self._finite_tensor(zero_loss)
            )
            max_logits, max_loss, _ = self._forward(max_ids, max_ids)
            metrics["max_ids_finite"] = (
                self._finite_tensor(max_logits) and self._finite_tensor(max_loss)
            )

            embedding_weight: nn.Parameter | None = None
            for name, module in self.model.named_modules():
                weight = getattr(module, "weight", None)
                is_embedding = (
                    isinstance(module, nn.Embedding)
                    or "emb" in name.lower()
                    or "embedding" in module.__class__.__name__.lower()
                )
                if is_embedding and isinstance(weight, nn.Parameter) and weight.ndim >= 2:
                    embedding_weight = weight
                    break

            if embedding_weight is not None:
                original = embedding_weight.detach().clone()
                metrics["embedding_scale_tested"] = True
                try:
                    with torch.no_grad():
                        embedding_weight.mul_(1e4)
                    extreme_logits, extreme_loss, _ = self._forward(max_ids, max_ids)
                    metrics["extreme_embedding_finite"] = (
                        self._finite_tensor(extreme_logits)
                        and self._finite_tensor(extreme_loss)
                    )
                    metrics["extreme_embedding_max_abs_logit"] = self._max_abs(
                        extreme_logits
                    )
                finally:
                    with torch.no_grad():
                        embedding_weight.copy_(original)

        metrics["passed"] = bool(
            metrics["zero_ids_finite"]
            and metrics["max_ids_finite"]
            and metrics["extreme_embedding_finite"]
        )
        return metrics

    def check_full_gradient_health(self) -> dict[str, Any]:
        self.model.zero_grad(set_to_none=True)
        ids = self._random_tokens()
        logits, supplied_loss, _ = self._forward(ids, ids)
        if supplied_loss is not None and supplied_loss.requires_grad:
            loss = supplied_loss.float()
        else:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                ids.reshape(-1),
            )
        if not torch.isfinite(loss):
            return {
                "passed": False,
                "loss_finite": False,
                "finite_gradients": False,
                "active_parameter_fraction": 0.0,
                "dead_parameters": ["loss_is_non_finite"],
            }
        loss.backward()

        active = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        finite = True
        nonzero_names: list[str] = []
        dead_names: list[str] = []
        for name, parameter in active:
            grad = parameter.grad
            if grad is None:
                dead_names.append(name)
                continue
            if not bool(torch.isfinite(grad).all()):
                finite = False
                dead_names.append(name)
                continue
            if bool(torch.count_nonzero(grad).item() > 0):
                nonzero_names.append(name)
            else:
                dead_names.append(name)
        fraction = len(nonzero_names) / max(1, len(active))
        return {
            "passed": finite and fraction >= 0.90,
            "loss_finite": True,
            "finite_gradients": finite,
            "active_parameters": len(active),
            "nonzero_gradient_parameters": len(nonzero_names),
            "active_parameter_fraction": fraction,
            "dead_parameters": dead_names[:50],
            "criterion": ">= 90% trainable parameters have finite non-zero gradients",
        }

    def check_representation_rank_no_collapse(self) -> dict[str, Any]:
        ids = self._random_tokens()
        with torch.no_grad():
            logits, _, _ = self._forward(ids)
        variance = float(logits.float().var(unbiased=False).cpu())
        if logits.shape[1] > 1:
            adjacent_delta = logits[:, 1:, :].float() - logits[:, :-1, :].float()
            max_position_delta = self._max_abs(adjacent_delta)
        else:
            max_position_delta = 0.0
        return {
            "passed": variance > 1e-4 and max_position_delta > 1e-5,
            "logit_variance": variance,
            "max_adjacent_position_difference": max_position_delta,
            "variance_threshold": 1e-4,
        }

    def check_long_horizon_state_boundedness(self) -> dict[str, Any]:
        max_context = None
        config = getattr(self.model, "config", None)
        if config is not None:
            if isinstance(config, dict):
                max_context = config.get("max_context") or config.get("max_position_embeddings")
            else:
                max_context = (
                    getattr(config, "max_context", None)
                    or getattr(config, "max_position_embeddings", None)
                )
        sequence_length = 256 if max_context is None else min(256, int(max_context))
        sequence_length = max(4, sequence_length)
        ids = self._random_tokens(batch=1, length=sequence_length)
        with torch.no_grad():
            logits, _, extras = self._forward(ids)
        logits_rms = torch.sqrt(logits.float().square().mean(dim=-1))
        max_rms = float(logits_rms.max().cpu())
        state_rms: float | None = None
        candidate_state = extras.get("state") if isinstance(extras, dict) else None
        if isinstance(candidate_state, torch.Tensor):
            candidate = candidate_state.float()
            if candidate.ndim < 2:
                state_rms = float(torch.sqrt(candidate.square().mean()).cpu())
            else:
                state_rms = float(
                    torch.sqrt(candidate.square().mean(dim=-1)).max().cpu()
                )
        limit_value = max(max_rms, state_rms if state_rms is not None else 0.0)
        return {
            "passed": math.isfinite(limit_value) and limit_value < 100.0,
            "sequence_length": sequence_length,
            "max_logits_rms": max_rms,
            "max_state_rms": state_rms,
            "strict_bound": 100.0,
        }

    def check_deterministic_eval_reproducibility(self) -> dict[str, Any]:
        ids = self._random_tokens()
        with torch.no_grad():
            torch.manual_seed(1729)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(1729)
            first, _, _ = self._forward(ids)
            torch.manual_seed(1729)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(1729)
            second, _, _ = self._forward(ids)
        difference = self._max_abs(first - second)
        return {
            "passed": difference < 1e-5,
            "max_logit_difference": difference,
            "criterion": "< 1e-5",
        }

    def run_all_checks(self) -> dict[str, Any]:
        """Run all six checks independently and restore the model's train mode."""
        was_training = self.model.training
        self.model.eval()
        check_methods = (
            self.check_causal_no_future_leak,
            self.check_extreme_and_zero_numerical_safety,
            self.check_full_gradient_health,
            self.check_representation_rank_no_collapse,
            self.check_long_horizon_state_boundedness,
            self.check_deterministic_eval_reproducibility,
        )
        results: dict[str, dict[str, Any]] = {}
        try:
            for name, method in zip(self.CHECK_NAMES, check_methods):
                try:
                    result = method()
                    results[name] = result
                except Exception as exc:  # an individual failed contract must not hide the rest
                    results[name] = {
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        finally:
            self.model.train(was_training)
            self._reset_stateful_modules()

        return {
            "passed": all(bool(result.get("passed")) for result in results.values()),
            "checks": results,
        }

    @staticmethod
    def format_report(results: dict[str, Any]) -> str:
        """Render a concise human-readable PASS/FAIL table for logs and CI."""
        lines = [
            "Q-Mini Pre-Flight Stability Audit",
            "=" * 36,
        ]
        checks = results.get("checks", {})
        for name in PreFlightAuditor.CHECK_NAMES:
            result = checks.get(name, {})
            status = "PASS" if result.get("passed") else "FAIL"
            details = []
            for key, value in result.items():
                if key in {"passed", "error"}:
                    continue
                if key == "dead_parameters":
                    details.append(f"{key}={len(value)}")
                else:
                    details.append(f"{key}={value}")
            if result.get("error"):
                details.append(str(result["error"]))
            suffix = " | " + ", ".join(details) if details else ""
            lines.append(f"[{status}] {name}{suffix}")
        lines.append("-" * 36)
        lines.append("OVERALL: " + ("PASS" if results.get("passed") else "FAIL"))
        return "\n".join(lines)
