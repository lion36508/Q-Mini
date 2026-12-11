from __future__ import annotations

import pytest
import torch
from torch import nn

from qmini.core import (
    EventSparseReLU2FFN,
    GlobalWorkspaceBridge,
    ManifoldHyperConnections,
    PortHamiltonianField,
    QMiniLDL,
    QMiniLDLConfig,
    SilentThinkingEngine,
    SinkhornSharedRoutedMoE,
    compute_lyapunov_ftle,
    sparsemax,
    project_birkhoff,
)


def test_mhc_birkhoff_doubly_stochastic_and_stability() -> None:
    torch.manual_seed(7)
    module = ManifoldHyperConnections(d_model=32, n_streams=4)
    streams = torch.randn(2, 3, 4, 32)

    def zero_layer(value: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(value)

    _, diagnostics = module(streams, zero_layer, return_diagnostics=True)
    matrix = diagnostics["residual_mix"].float()
    assert torch.all(matrix >= 0)
    torch.testing.assert_close(
        matrix.sum(dim=-1), torch.ones_like(matrix.sum(dim=-1)),
        atol=1e-4, rtol=1e-4,
    )
    torch.testing.assert_close(
        matrix.sum(dim=-2), torch.ones_like(matrix.sum(dim=-2)),
        atol=1e-4, rtol=1e-4,
    )
    singular = torch.linalg.matrix_norm(matrix, ord=2)
    assert float(singular.max().detach()) <= 1.001

    initial_norm = torch.linalg.vector_norm(streams.float())
    for _ in range(64):
        streams = module(streams, zero_layer)
    ratio = torch.linalg.vector_norm(streams.float()) / initial_norm
    assert float(ratio) <= 1.001


def test_sparsemax_exact_simplex_and_workspace_none() -> None:
    logits = torch.tensor(
        [[10.0, 0.0, -10.0], [0.2, 0.1, -0.3]],
        dtype=torch.float32,
        requires_grad=True,
    )
    probabilities = sparsemax(logits, dim=-1)
    assert torch.all(probabilities >= 0)
    torch.testing.assert_close(
        probabilities.sum(dim=-1),
        torch.ones(2),
        atol=1e-5,
        rtol=1e-5,
    )
    assert probabilities[0, 1].item() == 0.0
    assert probabilities[0, 2].item() == 0.0
    probabilities.square().sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    bridge = GlobalWorkspaceBridge(d_model=16, max_modules=4)
    modules = [
        torch.randn(2, 5, 16),
        torch.randn(2, 5, 16),
        torch.randn(2, 5, 16),
        None,
    ]
    fused, weights = bridge(modules)
    assert fused.shape == (2, 5, 16)
    assert weights.shape == (2, 5, 4)
    assert torch.count_nonzero(weights[..., 3]).item() == 0
    torch.testing.assert_close(
        weights.sum(dim=-1), torch.ones(2, 5),
        atol=1e-5, rtol=1e-5,
    )


def test_sparse_ffn_and_sinkhorn_moe_balance() -> None:
    torch.manual_seed(11)
    x = torch.randn(8, 16, 32, requires_grad=True)
    ffn = EventSparseReLU2FFN(32, 64, sparsity=0.75)
    output = ffn(x)
    assert output.shape == x.shape
    assert ffn.last_sparsity >= 0.74
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    moe = SinkhornSharedRoutedMoE(
        d_model=32,
        d_shared=48,
        d_expert=32,
        n_routed=4,
        top_k=2,
        sparsity=0.70,
    )
    moe.train()
    inputs = torch.randn(8, 32, 32)
    for _ in range(25):
        moe.zero_grad(set_to_none=True)
        loss = moe(inputs).float().square().mean()
        loss.backward()
        assert torch.isfinite(loss)
    assert torch.all(moe.expert_bias >= -2.0)
    assert torch.all(moe.expert_bias <= 2.0)
    load = moe.last_expert_load
    assert load.shape == (4,)
    assert torch.isfinite(load).all()
    assert float(load.min()) >= 0.10
    assert float(load.max()) <= 0.40
    assert abs(float(load.sum()) - 1.0) < 1e-5


def test_port_hamiltonian_energy_and_32_loop_stability() -> None:
    torch.manual_seed(13)
    field = PortHamiltonianField(d_model=128, rank_j=16, rank_r=16)
    g = torch.randn(2, 16, 128)
    rotated = field.rotation(g)
    dissipated = field.dissipation(g)
    skew_energy = (g.float() * rotated.float()).sum(dim=-1)
    dissipation_energy = (g.float() * dissipated.float()).sum(dim=-1)
    assert float(skew_energy.abs().max()) < 1e-5
    assert bool((dissipation_energy > 0).all())

    engine = SilentThinkingEngine(d_model=128, max_loops=32, tbptt_k=4)
    engine.train()
    anchor = torch.randn(2, 16, 128)
    result = engine(anchor, n_loops=32)
    state = result["state"]
    assert isinstance(state, torch.Tensor)
    assert torch.isfinite(state).all()
    assert float(torch.linalg.vector_norm(state.float(), dim=-1).max()) < 50.0
    p_exit = result["p_exit"]
    ctrl = result["ctrl_probs"]
    assert isinstance(p_exit, torch.Tensor)
    assert isinstance(ctrl, torch.Tensor)
    torch.testing.assert_close(
        p_exit.sum(dim=-1), torch.ones(2, 16),
        atol=1e-5, rtol=1e-5,
    )
    torch.testing.assert_close(
        ctrl.sum(dim=-1), torch.ones(2, 16),
        atol=1e-5, rtol=1e-5,
    )
    assert len(result["loop_states"]) == 32


def test_lyapunov_diagnostic_hysteresis_and_alu_hook() -> None:
    reference = torch.zeros(2, 3, 8)
    perturbation = torch.full_like(reference, 1e-3 / (8 ** 0.5))
    ftle, confidence = compute_lyapunov_ftle(
        reference, perturbation, eta0=1e-3, steps=2
    )
    assert torch.isfinite(ftle).all()
    assert torch.all((confidence > 0) & (confidence < 1))

    calls: list[int] = []

    def alu_callback(state: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        assert probabilities.shape == (*state.shape[:2], 3)
        return torch.zeros_like(state)

    engine = SilentThinkingEngine(
        d_model=16, max_loops=4, alu_callback=alu_callback
    )
    # Force the executive controller to request the ALU, making the hook test
    # deterministic rather than relying on random controller initialization.
    with torch.no_grad():
        engine.controller_projection.weight.zero_()
        engine.controller_projection.bias.copy_(torch.tensor([-5.0, 5.0, -5.0]))
    engine.eval()
    output = engine(
        torch.randn(2, 3, 16),
        n_loops=3,
        detect_chaos=True,
        deterministic=True,
    )
    assert calls
    assert torch.isfinite(output["lyapunov_ftle"]).all()
    assert torch.all((output["confidence"] > 0) & (output["confidence"] < 1))
    torch.testing.assert_close(
        output["p_exit"].sum(dim=-1), torch.ones(2, 3),
        atol=1e-5, rtol=1e-5,
    )


class _TinyLinear(nn.Linear):
    pass


class _TinyMemory(nn.Module):
    def __init__(self, d_model: int, n_heads: int, linear_cls=None, norm_cls=None):
        super().__init__()
        del n_heads, linear_cls, norm_cls
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, x, alpha=1.0, state=None):
        del alpha
        next_state = self.projection(x).mean(dim=1)
        if state is not None:
            next_state = next_state + state
        return self.projection(x), next_state

    def requery_frozen(self, query_hidden, state, alpha=1.0):
        del alpha
        return query_hidden + state.unsqueeze(1)


def _assert_finite_gradients(model: nn.Module) -> None:
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_full_qmini_ldl_presets_forward_backward_and_plugin() -> None:
    torch.manual_seed(17)
    config = QMiniLDLConfig.nano_2m(tbptt_k=2)
    model = QMiniLDL(config)
    model.train()
    ids = torch.randint(0, config.vocab_size, (2, 8))
    output = model(ids, targets=ids, n_loops=4, return_diagnostics=True)
    assert output["logits"].shape == (2, 8, config.vocab_size)
    for name in ("loss", "ce_loss", "mtp_loss", "kl_loss"):
        assert output[name] is not None and torch.isfinite(output[name])
    output["loss"].backward()
    _assert_finite_gradients(model)
    assert model.tok_emb.weight._is_embedding is True
    assert model.tok_emb.weight.grad is not None
    assert float(model.tok_emb.weight.grad.abs().sum()) > 0

    moe_cfg = QMiniLDLConfig.nano_2m(
        n_routed=4, top_k=2, d_shared=64, d_expert=48,
        vocab_size=256, max_loops=4, tbptt_k=2,
    )
    plugin = QMiniLDL(
        moe_cfg,
        linear_cls=_TinyLinear,
        memory_factory=_TinyMemory,
    )
    plugin_output = plugin(
        torch.randint(0, moe_cfg.vocab_size, (2, 6)),
        targets=torch.randint(0, moe_cfg.vocab_size, (2, 6)),
        n_loops=3,
    )
    assert torch.isfinite(plugin_output["loss"])
    plugin_output["loss"].backward()
    _assert_finite_gradients(plugin)


def _small_ldl_config(**overrides):
    values = dict(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_streams=4,
        l_prelude=1,
        l_core=2,
        l_coda=1,
        d_shared=48,
        d_expert=32,
        n_routed=0,
        top_k=1,
        max_loops=4,
        mtp_depth=1,
        ffn_sparsity=0.5,
        tbptt_k=2,
        dropout=0.0,
    )
    values.update(overrides)
    return QMiniLDLConfig(**values)


def test_ldl_future_tokens_cannot_change_prefix_with_routed_moe() -> None:
    torch.manual_seed(101)
    cfg = _small_ldl_config(n_routed=4, top_k=2)
    model = QMiniLDL(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    changed = tokens.clone()
    changed[:, 6:] = torch.randint(0, cfg.vocab_size, changed[:, 6:].shape)
    with torch.inference_mode():
        original = model(tokens, n_loops=4)["logits"]
        perturbed = model(changed, n_loops=4)["logits"]
    torch.testing.assert_close(
        original[:, :6], perturbed[:, :6], atol=2e-5, rtol=2e-5
    )


def test_ldl_streaming_state_matches_full_sequence_inference() -> None:
    torch.manual_seed(103)
    cfg = _small_ldl_config()
    model = QMiniLDL(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.inference_mode():
        full = model(tokens, n_loops=3)["logits"]
        first = model(tokens[:, :4], n_loops=3)
        second = model(tokens[:, 4:], states=first["states"], n_loops=3)
    streamed = torch.cat((first["logits"], second["logits"]), dim=1)
    torch.testing.assert_close(streamed, full, atol=3e-5, rtol=3e-5)
    assert len(first["states"]) == cfg.l_core
    assert len(second["states"]) == cfg.l_core
    for state in second["states"]:
        assert isinstance(state, torch.Tensor)
        assert torch.isfinite(state).all()


def test_ldl_all_ignored_targets_and_int32_targets_are_safe() -> None:
    torch.manual_seed(107)
    cfg = _small_ldl_config()
    model = QMiniLDL(cfg).train()
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    ignored = torch.full(tokens.shape, -100, dtype=torch.int32)
    output = model(tokens, targets=ignored, n_loops=2)
    assert torch.isfinite(output["loss"])
    assert torch.isfinite(output["ce_loss"])
    assert float(output["ce_loss"]) == 0.0
    assert torch.isfinite(output["mtp_loss"])
    assert float(output["mtp_loss"]) == 0.0


def test_ldl_rejects_bad_targets_and_misaligned_memory_states() -> None:
    cfg = _small_ldl_config()
    model = QMiniLDL(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (1, 5))
    with pytest.raises(ValueError, match="targets contains"):
        model(tokens, targets=torch.full_like(tokens, cfg.vocab_size))
    with pytest.raises(TypeError, match="torch.int32 or torch.int64"):
        model(tokens, targets=torch.zeros_like(tokens, dtype=torch.float32))
    with pytest.raises(ValueError, match="exactly"):
        model(tokens, states=[])


def test_routed_moe_is_token_causal_and_load_bias_uses_fraction_target() -> None:
    torch.manual_seed(109)
    moe = SinkhornSharedRoutedMoE(
        d_model=32, d_shared=48, d_expert=32,
        n_routed=4, top_k=2, sparsity=0.5, bias_lr=0.1,
    ).eval()
    x = torch.randn(2, 10, 32)
    changed = x.clone()
    changed[:, 6:] = torch.randn_like(changed[:, 6:]) * 10.0
    with torch.inference_mode():
        original = moe(x)
        perturbed = moe(changed)
    # Different GEMM batch shapes may change floating-point accumulation
    # by a few ULPs; causal independence is checked with a tight tolerance.
    torch.testing.assert_close(
        original[:, :6], perturbed[:, :6], atol=5e-7, rtol=5e-6
    )

    moe.update_load_bias(torch.full((4,), 0.25))
    torch.testing.assert_close(moe.expert_bias, torch.zeros(4))
    moe.update_load_bias(torch.tensor([0.40, 0.20, 0.20, 0.20]))
    torch.testing.assert_close(
        moe.expert_bias,
        torch.tensor([-0.1, 0.1, 0.1, 0.1]),
        atol=1e-6,
        rtol=0.0,
    )


def test_ldl_copy_gate_rejects_non_probability_rows() -> None:
    class BadCopyGate(nn.Module):
        def forward(self, hidden, logits):
            return torch.full_like(logits, -1.0), torch.ones(logits.shape[:-1])

    cfg = _small_ldl_config()
    model = QMiniLDL(cfg, copy_gate_module=BadCopyGate()).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 4))
    with torch.inference_mode(), pytest.raises(ValueError, match="finite, non-negative"):
        model(tokens, n_loops=2)


def test_birkhoff_refinement_is_independent_per_token() -> None:
    torch.manual_seed(113)
    logits = torch.randn(2, 12, 4, 4)
    perturbed = logits.clone()
    perturbed[:, 6:] = torch.randn_like(perturbed[:, 6:]) * 80.0
    original_mix = project_birkhoff(logits, max_iter=8, tolerance=1e-6)
    changed_mix = project_birkhoff(perturbed, max_iter=8, tolerance=1e-6)
    torch.testing.assert_close(
        original_mix[:, :6], changed_mix[:, :6], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        original_mix.sum(dim=-1), torch.ones_like(original_mix.sum(dim=-1)),
        atol=2e-5, rtol=2e-5,
    )
    torch.testing.assert_close(
        original_mix.sum(dim=-2), torch.ones_like(original_mix.sum(dim=-2)),
        atol=2e-5, rtol=2e-5,
    )


def test_silent_loop_early_exit_is_independent_per_token() -> None:
    engine = SilentThinkingEngine(
        d_model=16,
        max_loops=6,
        tbptt_k=2,
        kappa_budget=0.1,
        max_state_norm=20.0,
    ).eval()
    with torch.no_grad():
        for projection in engine.workspace.module_projections:
            projection.weight.zero_()
            if projection.bias is not None:
                projection.bias.zero_()
        engine.field.U_J.zero_()
        engine.field.V_J.zero_()
        engine.field.D_R.zero_()
        engine.field.input_projection.weight.zero_()
        engine.field.input_projection.bias.zero_()
        engine.field.input_projection.weight[0, 0] = 10.0
        engine.field.input_gate.fill_(1.0)
        engine.tau_projection.weight.zero_()
        engine.tau_projection.bias.zero_()
        engine.uncertainty_projection.weight.zero_()
        engine.uncertainty_projection.bias.fill_(-10.0)
        engine.halt_projection.weight.zero_()
        engine.halt_projection.bias.zero_()

    anchor = torch.zeros(1, 2, 16)
    anchor[:, 1, 0] = 10.0
    together = engine(anchor, n_loops=6, deterministic=True)
    alone = engine(anchor[:, :1], n_loops=6, deterministic=True)
    torch.testing.assert_close(
        together["state"][:, :1], alone["state"], atol=1e-6, rtol=1e-6
    )
