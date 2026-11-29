from __future__ import annotations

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
