from __future__ import annotations

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from qmini.stability import (
    CausalSinkhornRouter,
    DormantNeuronReviver,
    LossGatedCurriculum,
    LossSpikeCircuitBreaker,
    PreFlightAuditor,
    ProgressiveReZeroGate,
    TaskFirstGradShield,
    apply_doc_boundary_reset,
    output_z_loss,
    safe_arccosh,
    safe_exp,
    safe_l2_normalize,
    safe_norm,
    smooth_state_ceiling,
    softcap_logits,
    trust_region_clip_update,
    vicreg_anti_collapse_loss,
)


def test_safe_math_zero_and_boundary_gradients() -> None:
    x = torch.zeros(3, 8, dtype=torch.float32, requires_grad=True)
    normalized = safe_l2_normalize(x, dim=-1)
    assert torch.isfinite(normalized).all()
    zero_norm = safe_norm(x, dim=-1)
    assert torch.isfinite(zero_norm).all()
    zero_norm.sum().backward()
    assert x.grad is not None and torch.count_nonzero(x.grad).item() == 0
    x.grad = None
    normalized.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # Normalize(x) has a finite Jacobian at zero; it is not required to be zero.

    boundary = torch.tensor([1.0], requires_grad=True)
    value = safe_arccosh(boundary)
    value.sum().backward()
    assert boundary.grad is not None and torch.isfinite(boundary.grad).all()

    state = (torch.randn(2, 4, 16) * 1e6).requires_grad_()
    bounded = smooth_state_ceiling(state, max_norm=5.0, dims=(-2, -1))
    norm = torch.linalg.vector_norm(bounded.float(), dim=(-2, -1))
    assert bool((norm < 5.0).all())
    bounded.square().sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()

    logits = torch.tensor([-1e5, -30.0, 0.0, 30.0, 1e5])
    capped = softcap_logits(logits, cap=30.0)
    assert bool((capped > -30.0).all())
    assert bool((capped < 30.0).all())
    assert torch.isfinite(capped).all()
    assert torch.isfinite(safe_exp(torch.tensor([-1e6, 1e6]))).all()
    assert torch.isfinite(output_z_loss(logits)).all()

    reset_state = torch.ones(3, 4, 8)
    reset = apply_doc_boundary_reset(
        reset_state, torch.tensor([0, 1, 0], dtype=torch.bool)
    )
    assert torch.equal(reset[1], torch.zeros_like(reset[1]))
    assert torch.equal(reset[0], reset_state[0])
    assert torch.equal(reset[2], reset_state[2])

    gate = ProgressiveReZeroGate(dim=8)
    base, delta = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    assert torch.equal(gate(base, delta), base)
    assert torch.equal(gate(base, delta, schedule_scale=0.0), base)


def test_causal_sinkhorn_router_zero_future_leak_and_stream_parity() -> None:
    torch.manual_seed(23)
    router = CausalSinkhornRouter(
        d_model=64, n_experts=4, top_k=2, rho_c=0.95
    )
    router.eval()
    hidden = torch.randn(2, 16, 64)
    perturbed = hidden.clone()
    perturbed[:, 8:] = torch.randn_like(perturbed[:, 8:]) * 25.0

    router.reset_stream_state()
    original = router(hidden)
    router.reset_stream_state()
    changed = router(perturbed)
    assert torch.equal(original.weights[:, :8], changed.weights[:, :8])
    assert torch.equal(
        original.selected_experts[:, :8],
        changed.selected_experts[:, :8],
    )
    assert torch.equal(original.dense_weights[:, :8], changed.dense_weights[:, :8])

    # A carried state must make sequential T=1 routing match a T>1 pass.
    router.reset_stream_state()
    logits = router.router(hidden)
    initial_state = router.get_stream_state()
    full = router.forward_logits(logits, state=initial_state)
    state = initial_state
    chunks = []
    for index in range(logits.shape[1]):
        result = router.forward_logits(logits[:, index:index + 1], state=state)
        chunks.append(result.dense_weights)
        state = result.next_state
    sequential = torch.cat(chunks, dim=1)
    torch.testing.assert_close(
        sequential, full.dense_weights, atol=0.0, rtol=0.0
    )

    router.train()
    for _ in range(30):
        router(torch.randn(8, 16, 64))
    load = router(
        torch.randn(8, 16, 64)
    ).expert_load
    assert load.shape == (4,)
    assert torch.isfinite(load).all()
    assert float(load.min()) >= 0.12
    assert float(load.max()) <= 0.38
    assert abs(float(load.sum()) - 1.0) < 1e-6



def test_causal_router_load_bias_uses_normalized_fraction_target() -> None:
    router = CausalSinkhornRouter(
        d_model=16, n_experts=4, top_k=2, gamma_b=0.1
    )
    router.update_load_bias(torch.full((4,), 0.25))
    torch.testing.assert_close(router.expert_bias, torch.zeros(4))
    router.update_load_bias(torch.tensor([0.40, 0.20, 0.20, 0.20]))
    torch.testing.assert_close(
        router.expert_bias,
        torch.tensor([-0.1, 0.1, 0.1, 0.1]),
        atol=1e-6,
        rtol=0.0,
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        router.update_load_bias(torch.tensor([0.5, 0.5, 0.5, 0.5]))

def test_task_first_grad_shield_resolves_conflict_and_caps_norm() -> None:
    parameter = nn.Parameter(torch.tensor([1.0, -2.0, 3.0, 0.5]))
    main_loss = parameter.sum()
    auxiliary_loss = -10.0 * parameter.sum()

    shield = TaskFirstGradShield(max_aux_ratio=0.35)
    diagnostics = shield.apply(
        [parameter],
        main_loss,
        {"opposing_auxiliary": auxiliary_loss},
    )
    assert diagnostics["n_conflicts"] == 1
    assert parameter.grad is not None
    main_gradient = torch.ones_like(parameter)
    dot = torch.dot(parameter.grad, main_gradient)
    assert float(dot) > 0.0

    aux_equivalent = parameter.grad - main_gradient
    main_norm = torch.linalg.vector_norm(main_gradient)
    aux_norm = torch.linalg.vector_norm(aux_equivalent)
    assert float(aux_norm) <= 0.35 * float(main_norm) + 1e-5
    assert diagnostics["aux_norm_capped"] <= (
        0.35 * diagnostics["main_norm"] + 1e-5
    )


def test_trust_region_and_circuit_breaker() -> None:
    torch.manual_seed(29)
    weight = torch.randn(16, 16)
    update = torch.full_like(weight, 100.0)
    clipped = trust_region_clip_update(
        weight, update, max_rel_step=0.05
    )
    limit = 0.05 * torch.linalg.vector_norm(weight.float())
    assert torch.linalg.vector_norm(clipped.float()) <= limit + 1e-5

    breaker = LossSpikeCircuitBreaker(
        ema_decay=0.98,
        z_thresh=5.0,
        warmup_steps=50,
        max_consec_skips=5,
        lr_backoff=0.5,
    )
    for _ in range(60):
        result = breaker.check_step(2.0, 1.0)
        assert result["accept"] is True
    assert breaker.mean.dtype == torch.float32
    assert breaker.variance.dtype == torch.float32
    spike = breaker.check_step(50.0, 1.0)
    assert spike["accept"] is False
    assert "spike" in spike["reason"]
    non_finite = breaker.check_step(float("nan"), 1.0)
    assert non_finite["accept"] is False
    for _ in range(3):
        final = breaker.check_step(float("nan"), 1.0)
    assert final["lr_mult"] == 0.5
    assert final["consec_skips"] == 5
    assert breaker.needs_restore is True


def test_vicreg_dormant_reviver_and_loss_gated_curriculum() -> None:
    collapsed = torch.ones(64, 16)
    random_features = torch.randn(256, 16)
    collapsed_loss = vicreg_anti_collapse_loss(collapsed)
    random_loss = vicreg_anti_collapse_loss(random_features)
    assert float(collapsed_loss) > 0.8
    assert float(random_loss) < 0.10

    torch.manual_seed(31)
    d_hidden = 10
    activations = torch.randn(4, 8, d_hidden)
    activations[..., :5] = 0.0
    w_in = nn.Parameter(torch.randn(d_hidden, 12))
    w_out = nn.Parameter(torch.randn(7, d_hidden))
    reviver = DormantNeuronReviver(
        d_hidden, ema_decay=0.99, dead_thresh=1e-3, revive_scale=0.05
    )
    reviver.update_stats(activations)
    before = activations @ w_out.t()
    incoming_before = w_in.detach().clone()
    revived = reviver.revive_if_needed(w_in, w_out)
    after = activations @ w_out.t()
    assert revived == 5
    assert torch.equal(before, after)
    assert torch.count_nonzero(w_in[:5] - incoming_before[:5]).item() > 0
    assert torch.count_nonzero(w_in[:5]).item() > 0
    assert reviver.last_revived_indices.numel() == revived
    assert torch.count_nonzero(w_out[:, :5]).item() == 0

    curriculum = LossGatedCurriculum()
    assert curriculum.update(10.0)["stage"] == 0
    for _ in range(10):
        assert curriculum.update(10.0)["stage"] == 0
    schedule = curriculum.current_schedule()
    assert schedule["max_loops"] == 1
    for _ in range(100):
        schedule = curriculum.update(0.5)
        if schedule["stage"] > 0:
            break
    assert schedule["stage"] == 1
    assert schedule["cognitive_gate_scale"] == 0.35
    assert curriculum.loss_ema is not None
    assert curriculum.loss_ema.dtype == torch.float32


class _FutureLeakingModel(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        # Symmetric padding intentionally lets position t read token t+1.
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, input_ids, targets=None):
        hidden = self.embedding(input_ids).transpose(1, 2)
        hidden = torch.tanh(self.conv(hidden)).transpose(1, 2)
        logits = self.head(hidden)
        loss = (
            F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if targets is not None else None
        )
        return {"logits": logits, "loss": loss}


class _CleanCausalMiniModel(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 16, n_experts: int = 4):
        super().__init__()
        self.config = type("Config", (), {"max_context": 256})()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.causal_conv = nn.Conv1d(dim, dim, kernel_size=3)
        self.router = CausalSinkhornRouter(
            d_model=dim, n_experts=n_experts, top_k=2, gamma_b=0.0
        )
        self.expert_codes = nn.Parameter(torch.randn(n_experts, dim) * 0.02)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, input_ids, targets=None):
        hidden = self.embedding(input_ids).transpose(1, 2)
        hidden = F.pad(hidden, (2, 0))
        hidden = self.causal_conv(hidden).transpose(1, 2)
        hidden = safe_l2_normalize(hidden, dim=-1)
        routes = self.router(hidden)
        context = routes.dense_weights @ self.expert_codes
        logits = softcap_logits(self.head(hidden + 0.1 * context))
        loss = (
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
            if targets is not None else None
        )
        return {"logits": logits, "loss": loss}


def test_preflight_auditor_catches_leaky_model_and_passes_clean_model() -> None:
    leaky = _FutureLeakingModel()
    leaky_audit = PreFlightAuditor(
        leaky, vocab_size=32, seq_len=16, device="cpu"
    ).run_all_checks()
    causal_result = leaky_audit["checks"]["check_causal_no_future_leak"]
    assert causal_result["passed"] is False
    assert leaky_audit["passed"] is False

    clean = _CleanCausalMiniModel()
    auditor = PreFlightAuditor(
        clean, vocab_size=32, seq_len=16, device="cpu"
    )
    result = auditor.run_all_checks()
    assert result["passed"] is True, auditor.format_report(result)
    assert all(check["passed"] for check in result["checks"].values())
    assert "OVERALL: PASS" in auditor.format_report(result)


def test_safe_math_rejects_nan_and_infinite_parameters() -> None:
    with pytest.raises(ValueError, match="finite positive"):
        safe_norm(torch.ones(2), eps=float("nan"))
    with pytest.raises(ValueError, match="finite positive"):
        safe_exp(torch.ones(2), max_val=float("inf"))


def test_causal_router_rejects_invalid_logits_and_stream_state() -> None:
    router = CausalSinkhornRouter(d_model=8, n_experts=4, top_k=2)
    logits = torch.zeros(1, 3, 4)
    bad_logits = logits.clone()
    bad_logits[0, 1, 2] = float("nan")
    with pytest.raises(ValueError, match="logits must be finite"):
        router.forward_logits(bad_logits)
    bad_state = router.get_stream_state()
    bad_state.ema_col_load = torch.tensor([0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="must sum to 1.0"):
        router.forward_logits(logits, state=bad_state)


def test_preflight_does_not_swallow_internal_forward_typeerror() -> None:
    class BrokenForward(nn.Module):
        def forward(self, input_ids, targets=None):
            raise TypeError("internal forward contract bug")

    auditor = PreFlightAuditor(BrokenForward(), vocab_size=16, seq_len=4)
    with pytest.raises(TypeError, match="internal forward contract bug"):
        auditor._forward(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long))
