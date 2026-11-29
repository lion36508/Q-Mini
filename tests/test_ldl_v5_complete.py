from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

# The standalone reference module lives at repository root. Resolve it explicitly
# because pytest may import this file as part of the tests package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qmini_ldl_v5_complete import (
    AutoHealCircuitBreaker,
    FastTwoPassPCGradShield,
    LosslessMTPSpeculativeDecoder,
    QMiniLDLv5,
    ZAME6Memory,
    run_self_tests,
)


def test_ten_reference_self_checks():
    run_self_tests()


def test_full_model_forward_backward_cpu():
    torch.manual_seed(7)
    model = QMiniLDLv5(
        vocab_size=64, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=8, max_loops=2, chunk_size=3,
    )
    ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))
    eos = torch.zeros_like(ids, dtype=torch.bool)
    eos[0, 3] = True
    out = model(ids, targets=targets, eos_mask=eos)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.embedding.weight.grad is not None


def test_memory_streaming_state_parity():
    torch.manual_seed(11)
    memory = ZAME6Memory(32, n_banks=3, top_banks=2, n_slots=8, chunk_size=4).eval()
    x = torch.randn(2, 11, 32)
    eos = torch.zeros(2, 11, dtype=torch.bool)
    eos[1, 5] = True
    full, full_state = memory(x, eos_mask=eos)
    a, state = memory(x[:, :6], eos_mask=eos[:, :6])
    b, state = memory(x[:, 6:], eos_mask=eos[:, 6:], state=state)
    joined = torch.cat((a, b), dim=1)
    # Different chunk partitioning changes FP32 reduction/solve order; test
    # numerical stream parity at a tolerance appropriate for the triangular
    # solver rather than requiring bitwise-identical floating-point paths.
    torch.testing.assert_close(full, joined, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        full_state["banks"], state["banks"], rtol=1e-5, atol=1e-5
    )
    assert torch.equal(full_state["epi_valid"], state["epi_valid"])


class _CountingModel:
    """The state count records how many input tokens have been consumed."""
    def __call__(self, ids, states=None):
        count = 0 if states is None else int(states["count"])
        count += ids.shape[1]
        logits = torch.zeros((1, ids.shape[1], 5))
        logits[..., 1] = 5.0
        hidden = torch.zeros((1, ids.shape[1], 4))
        return {"logits": logits, "h_final": hidden, "states": {"count": count}}

    def mtp_logits(self, hidden, next_ids):
        logits = torch.zeros((1, 1, 5))
        logits[..., 2] = 5.0
        return logits


def test_speculative_decoder_does_not_double_advance_state():
    torch.manual_seed(3)
    decoder = LosslessMTPSpeculativeDecoder()
    model = _CountingModel()
    emitted, state, accepted = decoder.step(
        model, torch.tensor([[0]]), states=None, temperature=1.0
    )
    # First call consumes the prompt token; verification consumes token-1 only.
    # The emitted token-2 remains unprocessed and is the caller's next input.
    assert state["count"] == 2
    assert len(emitted) == 2
    assert emitted[0] == 1


def test_all_padding_batch_has_no_auxiliary_training_signal():
    model = QMiniLDLv5(
        vocab_size=32, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=2, chunk_size=2,
    )
    ids = torch.randint(0, 32, (1, 5))
    targets = torch.full_like(ids, -100)
    out = model(ids, targets=targets)
    assert torch.isfinite(out["loss"])
    assert float(out["ce_loss"].detach()) == 0.0
    assert float(out["z_loss"].detach()) == 0.0
    assert float(out["mtp_loss"].detach()) == 0.0
    assert float(out["loss"].detach()) == 0.0
    out["loss"].backward()


def test_pcgrad_projects_conflicting_auxiliary_gradient_and_caps_norm():
    from qmini_ldl_v5_complete import FastTwoPassPCGradShield

    p = nn.Parameter(torch.tensor([1.0, 1.0]))
    main = p[0] - p[1]
    aux = -p[0]
    stats = FastTwoPassPCGradShield(max_aux_ratio=0.25).backward([p], main, aux)
    g_main = torch.tensor([1.0, -1.0])
    assert stats["conflict"] is True
    assert torch.dot(p.grad, g_main) >= -1e-6
    assert stats["aux_norm_capped"] <= 0.25 * stats["main_norm"] + 1e-6


def test_healer_restores_optimizer_moments_and_reduces_learning_rate():
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    (model(torch.ones(1, 2)).sum()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    before_state = {
        p: {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[p].items()}
        for p in model.parameters()
    }
    healer = AutoHealCircuitBreaker(model, opt, warmup=0, max_skips=1)
    (model(torch.full((1, 2), 3.0)).sum()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert healer.check_and_heal(model, opt, float("nan"), float("inf")) is False
    assert opt.param_groups[0]["lr"] == 0.01
    for p in model.parameters():
        for key, value in before_state[p].items():
            if torch.is_tensor(value):
                assert torch.equal(opt.state[p][key].cpu(), value.cpu())
            else:
                assert opt.state[p][key] == value


def test_muon_5sym_step_is_bounded_by_group_scale():
    from qmini_ldl_v5_complete import GroupLiquidLinear, Muon5Sym, quantize_5sym_group64

    layer = GroupLiquidLinear(64, 64, bias=False)
    old = layer.weight.detach().clone()
    _, _, scales = quantize_5sym_group64(old)
    optimizer = Muon5Sym([layer.weight], lr=0.5, weight_decay=0.5, max_rel_step=0.05)
    layer.weight.grad = torch.full_like(layer.weight, 100.0)
    optimizer.step()
    bound = scales.expand(-1, -1, 64).reshape_as(old) * 0.24
    assert torch.isfinite(layer.weight).all()
    assert torch.all((layer.weight.detach() - old).abs() <= bound + 1e-6)


def test_fisher_sleep_protects_high_fisher_parameters():
    from qmini_ldl_v5_complete import FisherSleepConsolidator

    layer = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
    sleep = FisherSleepConsolidator(layer)
    parameter = layer.weight
    sleep.fisher[id(parameter)][:2].fill_(1000.0)
    sleep.fisher[id(parameter)][2:].fill_(0.01)
    before = parameter.detach().clone()
    changed = sleep.sleep_step(
        parameter,
        torch.full_like(parameter, -0.05),
        torch.full_like(parameter, 0.1),
        lr_sleep=0.05,
    )
    assert changed > 0
    assert torch.equal(parameter[:2], before[:2])
    assert (parameter[2:] != before[2:]).any()


def test_actual_one_batch_training_step_updates_model():
    from qmini_ldl_v5_complete import (
        FastTwoPassPCGradShield,
        Muon5Sym,
        train_one_batch,
    )

    torch.manual_seed(23)
    model = QMiniLDLv5(
        vocab_size=48, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=3,
    )
    optimizer = Muon5Sym(model.parameters(), lr=1e-3, max_rel_step=0.05)
    ids = torch.randint(0, 48, (1, 6))
    labels = torch.randint(0, 48, (1, 6))
    before = model.embedding.weight.detach().clone()
    result = train_one_batch(
        model, optimizer, ids, labels,
        shield=FastTwoPassPCGradShield(max_aux_ratio=0.35),
    )
    assert result["updated"] is True
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert not torch.equal(before, model.embedding.weight.detach())



def test_sheaf_energy_is_non_increasing():
    from qmini_ldl_v5_complete import CellularSheafConsistency

    torch.manual_seed(31)
    sheaf = CellularSheafConsistency(d_model=32, d_edge=16, n_steps=1)
    streams = torch.randn(2, 5, 4, 32)
    _, energy_after = sheaf(streams)
    assert torch.all(sheaf.last_energy_after <= sheaf.last_energy_before + 1e-5)
    assert torch.isfinite(energy_after).all()


def test_model_alu_executes_and_persists_register_state():
    model = QMiniLDLv5(
        vocab_size=40, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    ).eval()
    ids = torch.randint(0, 40, (1, 4))
    registers = torch.zeros(1, 32, dtype=torch.float64)
    valid = torch.zeros(1, 32, dtype=torch.bool)
    registers[0, 0], registers[0, 1] = 3.0, 5.0
    valid[0, 0] = valid[0, 1] = True
    with torch.no_grad():
        first = model(
            ids, run_alu=True, alu_registers=registers, alu_valid=valid,
            alu_command=(2, 0, 1, 2),
        )
        assert first["alu"]["valid_result"].tolist() == [True]
        assert float(first["alu"]["value"][0]) == 15.0
        second = model(
            ids[:, :1], states=first["states"], run_alu=True,
            alu_command=(0, 2, 2, 3),
        )
    assert float(second["states"]["alu_registers"][0, 3]) == 30.0
    assert bool(second["states"]["alu_valid"][0, 3])


def test_integrated_preflight_auditor_and_lyapunov_diagnostic():
    from qmini_ldl_v5_complete import estimate_lyapunov_ftle, run_preflight_audit

    model = QMiniLDLv5(
        vocab_size=32, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=4,
    )
    report = run_preflight_audit(model)
    assert len(report["checks"]) == 7
    assert all(isinstance(item, tuple) and len(item) == 2 for item in report["checks"].values())
    ids = torch.randint(0, 32, (1, 6))
    ftle, confidence = estimate_lyapunov_ftle(model, ids, epsilon=1e-3, steps=1)
    assert torch.isfinite(ftle)
    assert torch.isfinite(confidence)
    assert 0.0 <= float(confidence) <= 1.0


def test_integrated_alu_grpo_loss_is_trainable():
    model = QMiniLDLv5(
        vocab_size=32, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    ids = torch.randint(0, 32, (2, 4))
    registers = torch.zeros(2, 32, dtype=torch.float64)
    valid = torch.zeros(2, 32, dtype=torch.bool)
    registers[:, 0], registers[:, 1] = 3.0, 4.0
    valid[:, 0] = valid[:, 1] = True
    with torch.no_grad():
        old = model(
            ids, run_alu=True, alu_registers=registers, alu_valid=valid,
            alu_command=(2, 0, 1, 2),
        )["alu"]["log_prob"]
    result = model(
        ids, targets=torch.randint(0, 32, (2, 4)), run_alu=True,
        alu_registers=registers, alu_valid=valid,
        alu_command=(2, 0, 1, 2), alu_rewards=torch.tensor([1.0, 0.0]),
        alu_old_log_prob=old.detach() + 0.05,
    )
    assert torch.isfinite(result["grpo_loss"])
    result["loss"].backward()
    assert model.alu.op.weight.grad is not None
    assert model.alu.op.weight.grad.abs().sum() > 0
    assert model.alu_fuse.weight.grad is not None
    assert model.alu_fuse.weight.grad.abs().sum() > 0
    assert model.alu.num_encoder.projection.weight.grad is not None
    assert model.alu.num_encoder.projection.weight.grad.abs().sum() > 0



def test_qma6_archive_roundtrip_bit_budget_and_crc(tmp_path):
    import numpy as np
    from qmini_ldl_v5_complete import (
        GroupLiquidLinear,
        load_qma_into_model,
        load_qma_v2,
        pack_6bit_scales,
        save_qma_v2,
        unpack_6bit_scales,
    )

    scale_codes = np.arange(64, dtype=np.uint8)
    assert np.array_equal(
        unpack_6bit_scales(pack_6bit_scales(scale_codes), 64), scale_codes
    )
    torch.manual_seed(101)
    model = nn.Sequential(
        GroupLiquidLinear(64, 64, bias=True),
        nn.Linear(64, 4, bias=True),
    )
    archive = tmp_path / "reference.qma"
    stats = save_qma_v2(
        archive, model, config={"name": "ldl-v5-test"}, tokenizer_bytes=b"tok-bytes"
    )
    assert stats["q5_params"] == model[0].weight.numel()
    assert stats["q5_bits_per_param"] <= 2.85
    header, state, tokenizer = load_qma_v2(archive)
    assert header["format"] == "qmini-ldl-5sym-v2"
    assert tokenizer == b"tok-bytes"
    assert set(state) == set(model.state_dict())
    assert state["0.weight"].shape == model[0].weight.shape
    clone = nn.Sequential(
        GroupLiquidLinear(64, 64, bias=True),
        nn.Linear(64, 4, bias=True),
    )
    load_qma_into_model(clone, archive)
    assert torch.isfinite(clone[0].weight).all()
    corrupted = bytearray(archive.read_bytes())
    corrupted[-1] ^= 0x80
    archive.write_bytes(corrupted)
    try:
        load_qma_v2(archive)
    except ValueError:
        pass
    else:
        raise AssertionError("QMA6 corruption was not detected")

    header_archive = tmp_path / "header-corrupt.qma"
    save_qma_v2(
        header_archive, model, config={"name": "ldl-v5-test"}, tokenizer_bytes=b"tok-bytes"
    )
    raw = bytearray(header_archive.read_bytes())
    header_len = int.from_bytes(raw[4:8], "little")
    header_start, header_end = 8, 8 + header_len
    header = raw[header_start:header_end]
    marker_bytes = b"ldl-v5-test"
    offset = header.find(marker_bytes)
    assert offset >= 0
    header[offset] = ord("x")
    raw[header_start:header_end] = header
    header_archive.write_bytes(raw)
    try:
        load_qma_v2(header_archive)
    except ValueError as exc:
        assert "CRC32 checksum mismatch" in str(exc)
    else:
        raise AssertionError("QMA6 header metadata corruption was not detected")



def test_induction_copy_is_causal_and_streaming_exact():
    from qmini_ldl_v5_complete import InductionCopyCircuit

    torch.manual_seed(41)
    circuit = InductionCopyCircuit(32, n_slots=8).eval()
    x = torch.randn(2, 7, 32)
    x[:, 2] = x[:, 0]
    full, state_full = circuit(x)
    assert torch.allclose(full[:, 0], torch.zeros_like(full[:, 0]))
    assert full[:, 2].norm(dim=-1).min() > 0.0

    altered = x.clone()
    altered[:, 5:] = torch.randn_like(altered[:, 5:])
    changed, _ = circuit(altered)
    assert torch.allclose(full[:, :5], changed[:, :5], atol=1e-6)

    left, state = circuit(x[:, :3])
    right, state = circuit(x[:, 3:], state=state)
    assert torch.allclose(full, torch.cat((left, right), dim=1), atol=1e-6)
    assert torch.equal(state_full["cursor"], state["cursor"])
    assert torch.equal(state_full["valid"], state["valid"])


def test_induction_copy_eos_hard_resets_memory():
    from qmini_ldl_v5_complete import InductionCopyCircuit

    circuit = InductionCopyCircuit(16, n_slots=4).eval()
    x = torch.randn(1, 4, 16)
    x[:, 1] = x[:, 0]
    eos = torch.zeros(1, 4, dtype=torch.bool)
    eos[:, 1] = True
    output, state = circuit(x, eos_mask=eos)
    # EOS clears before reading, so the repeated key cannot retrieve the pre-EOS slot.
    assert torch.allclose(output[:, 1], torch.zeros_like(output[:, 1]))
    assert state["valid"].any()


def test_global_workspace_uses_sparsemax_simplex_weights():
    from qmini_ldl_v5_complete import GlobalWorkspaceBridge

    workspace = GlobalWorkspaceBridge(32, max_modules=3)
    modules = [torch.randn(2, 5, 32) for _ in range(3)]
    fused, weights = workspace(modules)
    assert fused.shape == modules[0].shape
    assert torch.isfinite(fused).all() and torch.isfinite(weights).all()
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5)


def test_fourier_numerical_encoder_handles_extreme_float64_values():
    from qmini_ldl_v5_complete import FourierNumericalEncoder

    encoder = FourierNumericalEncoder(24)
    values = torch.tensor([987654321.0 * 123456.0, 0.0, -1e15], dtype=torch.float64)
    valid = torch.tensor([True, True, False])
    encoded = encoder(values, valid)
    assert encoded.shape == (3, 24)
    assert torch.isfinite(encoded).all()


def test_nano_2m_preset_is_64_slot_attention_free_shape():
    model = QMiniLDLv5.nano_2m()
    assert model.vocab_size == 4096
    assert model.d_model == 160
    assert model.memory.n_epi_slots == 64
    assert model.induction.n_slots == 64
    assert 1_800_000 <= model.parameter_count <= 2_600_000


def test_full_model_streaming_prefix_matches_batched_execution():
    torch.manual_seed(53)
    model = QMiniLDLv5(
        vocab_size=48, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=8, max_loops=1, chunk_size=3,
    ).eval()
    ids = torch.randint(0, 48, (1, 9))
    eos = torch.zeros_like(ids, dtype=torch.bool)
    eos[0, 6] = True
    with torch.no_grad():
        whole = model(ids, eos_mask=eos, n_loops=1)
        first = model(ids[:, :4], eos_mask=eos[:, :4], n_loops=1)
        second = model(
            ids[:, 4:], states=first["states"],
            eos_mask=eos[:, 4:], n_loops=1,
        )
    assert torch.allclose(whole["logits"][:, 4:], second["logits"], atol=2e-5)
    assert torch.equal(whole["states"]["induction"]["cursor"],
                       second["states"]["induction"]["cursor"])
    assert torch.allclose(
        whole["states"]["router_loads"][0],
        second["states"]["router_loads"][0],
        atol=1e-7,
    )



def test_causal_sinkhorn_router_prefix_independence_and_load_balance():
    from qmini_ldl_v5_complete import CausalSinkhornRouter

    torch.manual_seed(61)
    router = CausalSinkhornRouter(
        d_model=24, n_experts=4, top_k=2, tau=0.35,
        rho=0.9, sinkhorn_iters=5,
    ).eval()
    x = torch.randn(8, 9, 24)
    altered = x.clone()
    altered[:, 5:] = torch.randn_like(altered[:, 5:]) * 4.0
    load_before = router.ema_load.clone()
    idx_a, weight_a = router(x)
    idx_b, weight_b = router(altered)
    assert torch.equal(idx_a[:, :5], idx_b[:, :5])
    assert torch.allclose(weight_a[:, :5], weight_b[:, :5], atol=1e-7)
    assert torch.all(weight_a >= 0)
    assert torch.allclose(weight_a.sum(dim=-1), torch.ones(8, 9), atol=1e-6)
    # Evaluation is side-effect free.
    assert torch.equal(router.ema_load, load_before)

    router.train()
    ema_before = router.ema_load.clone()
    idx, weights = router(x)
    assert torch.isfinite(weights).all()
    # Per-loop routing does not commit future-token aggregates to module state.
    assert torch.equal(router.ema_load, ema_before)
    old_bias = router.expert_bias.clone()
    router.update_sequence_load(idx)
    assert torch.isfinite(router.ema_load).all()
    assert torch.allclose(router.ema_load.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.all(router.ema_load >= 0)
    assert torch.isfinite(router.expert_bias).all()
    assert torch.all(router.expert_bias.abs() <= 2.0)
    assert not torch.isnan(old_bias).any()




def test_causal_sinkhorn_router_stream_state_matches_full_sequence():
    from qmini_ldl_v5_complete import CausalSinkhornRouter

    torch.manual_seed(83)
    router = CausalSinkhornRouter(
        d_model=24, n_experts=4, top_k=2, rho=0.9, sinkhorn_iters=4
    ).eval()
    x = torch.randn(4, 11, 24)
    idx_full, w_full, final_full = router(x, return_state=True)
    idx_a, w_a, state_a = router(x[:, :6], return_state=True)
    idx_b, w_b, state_b = router(
        x[:, 6:], initial_load=state_a, return_state=True
    )
    assert torch.equal(idx_full, torch.cat((idx_a, idx_b), dim=1))
    assert torch.allclose(w_full, torch.cat((w_a, w_b), dim=1), atol=1e-7)
    assert torch.allclose(final_full, state_b, atol=1e-7)



def test_causal_sinkhorn_router_stream_suffix_does_not_change_prefix():
    from qmini_ldl_v5_complete import CausalSinkhornRouter

    torch.manual_seed(67)
    router = CausalSinkhornRouter(16, n_experts=5, top_k=2).eval()
    x = torch.randn(2, 12, 16)
    y = x.clone()
    y[:, 7:] = y[:, 7:] * -9.0
    i1, w1 = router(x)
    i2, w2 = router(y)
    assert torch.equal(i1[:, :7], i2[:, :7])
    assert torch.allclose(w1[:, :7], w2[:, :7], atol=1e-7)



def test_induction_copy_value_projection_receives_training_gradient():
    from qmini_ldl_v5_complete import InductionCopyCircuit

    torch.manual_seed(71)
    circuit = InductionCopyCircuit(32, n_slots=8, threshold=0.5)
    x = torch.randn(2, 4, 32)
    x[:, 1] = x[:, 0]
    retrieved, _ = circuit(x)
    loss = retrieved[:, 1].square().mean()
    loss.backward()
    assert circuit.value_proj.weight.grad is not None
    assert torch.isfinite(circuit.value_proj.weight.grad).all()
    assert circuit.value_proj.weight.grad.abs().sum() > 0
    assert circuit.key_proj.weight.grad is not None
    assert circuit.key_proj.weight.grad.abs().sum() > 0



def test_mqar_overwrite_and_parity_benchmark_batch_contracts():
    from qmini_ldl_v5_complete import (
        make_mqar_overwrite_batch,
        make_parity_batch,
        evaluate_masked_accuracy,
        QMiniLDLv5,
    )

    torch.manual_seed(79)
    mqar_x, mqar_y = make_mqar_overwrite_batch(
        batch_size=3, n_pairs=4, vocab_size=48
    )
    assert mqar_x.shape == (3, 18)
    assert (mqar_y != -100).sum(dim=1).tolist() == [1, 1, 1]
    assert torch.all(mqar_y[:, :-1] == -100)
    parity_x, parity_y = make_parity_batch(
        batch_size=5, sequence_length=13, vocab_size=48
    )
    assert parity_x.shape == parity_y.shape == (5, 13)
    assert torch.all(parity_y[:, :-1] == -100)
    assert set(parity_x.unique().tolist()).issubset({2, 3})
    assert set(parity_y[:, -1].unique().tolist()).issubset({4, 5})

    model = QMiniLDLv5(
        vocab_size=48, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=3,
    )
    result = evaluate_masked_accuracy(model, [(mqar_x, mqar_y), (parity_x, parity_y)])
    assert result["total"] == 8
    assert 0.0 <= result["accuracy"] <= 1.0



def test_lossless_speculative_decoder_accepts_nested_stream_states():
    from qmini_ldl_v5_complete import LosslessMTPSpeculativeDecoder

    torch.manual_seed(89)
    model = QMiniLDLv5(
        vocab_size=40, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=8, max_loops=2, chunk_size=3,
    ).eval()
    decoder = LosslessMTPSpeculativeDecoder()
    token = torch.tensor([[3]], dtype=torch.long)
    first_tokens, state, accepted_1 = decoder.step(model, token, states=None)
    assert len(first_tokens) == 2
    assert "memory" in state and "induction" in state and "router_loads" in state
    second_tokens, state_2, accepted_2 = decoder.step(
        model, torch.tensor([[first_tokens[-1]]]), states=state
    )
    assert len(second_tokens) == 2
    assert "memory" in state_2 and "induction" in state_2 and "router_loads" in state_2



def test_train_one_batch_accepts_alu_grpo_objective_kwargs():
    from qmini_ldl_v5_complete import (
        FastTwoPassPCGradShield,
        QMiniLDLv5,
        train_one_batch,
    )

    torch.manual_seed(97)
    model = QMiniLDLv5(
        vocab_size=40, d_model=32, d_hidden=64, n_banks=2,
        top_banks=1, n_slots=8, max_loops=1, chunk_size=3,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 40, (2, 5))
    labels = torch.randint(0, 40, (2, 5))
    registers = torch.zeros(2, 32, dtype=torch.float64)
    valid = torch.zeros(2, 32, dtype=torch.bool)
    registers[:, 0], registers[:, 1] = 3.0, 4.0
    valid[:, 0] = valid[:, 1] = True
    before = model.alu_fuse.weight.detach().clone()
    result = train_one_batch(
        model, optimizer, ids, labels,
        shield=FastTwoPassPCGradShield(max_aux_ratio=0.35),
        forward_kwargs={
            "run_alu": True,
            "alu_registers": registers,
            "alu_valid": valid,
            "alu_command": (2, 0, 1, 2),
            "alu_rewards": torch.tensor([1.0, 0.0]),
            "alu_old_log_prob": torch.zeros(2),
        },
    )
    assert result["updated"] is True
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert not torch.equal(before, model.alu_fuse.weight.detach())



def test_muon_uses_nondefault_5sym_group_size():
    from qmini_ldl_v5_complete import GroupLiquidLinear, Muon5Sym, quantize_5sym_group64

    torch.manual_seed(103)
    layer = GroupLiquidLinear(96, 32, bias=False, group_size=32)
    before = layer.weight.detach().clone()
    _, _, scales = quantize_5sym_group64(before, group_size=32)
    optimizer = Muon5Sym([layer.weight], lr=0.4, weight_decay=0.2)
    layer.weight.grad = torch.randn_like(layer.weight) * 50.0
    optimizer.step()
    bound = scales.expand(-1, -1, 32).reshape_as(before) * 0.24
    assert torch.isfinite(layer.weight).all()
    assert torch.all((layer.weight.detach() - before).abs() <= bound + 1e-6)


def test_train_one_batch_rejects_reserved_forward_kwargs():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_one_batch

    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 16, (1, 3))
    labels = torch.randint(0, 16, (1, 3))
    try:
        train_one_batch(
            model, optimizer, ids, labels,
            forward_kwargs={"targets": labels},
        )
    except ValueError as exc:
        assert "cannot override core arguments" in str(exc)
    else:
        raise AssertionError("reserved forward argument was accepted")



def test_archive_packers_reject_overflow_and_malformed_lengths():
    import numpy as np
    from qmini_ldl_v5_complete import (
        pack_6bit_scales,
        pack_base5,
        unpack_6bit_scales,
        unpack_base5_nodiv,
    )

    for values, packer in (
        (np.array([256], dtype=np.int64), pack_base5),
        (np.array([-1], dtype=np.int64), pack_base5),
        (np.array([5], dtype=np.int64), pack_base5),
        (np.array([256], dtype=np.int64), pack_6bit_scales),
        (np.array([-1], dtype=np.int64), pack_6bit_scales),
        (np.array([64], dtype=np.int64), pack_6bit_scales),
    ):
        try:
            packer(values)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid integer code was accepted")
    try:
        unpack_base5_nodiv(bytes([0, 0]), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Trailing Base-5 byte was accepted")
    try:
        unpack_6bit_scales(bytes([0, 0, 0, 0, 0, 0]), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Trailing 6-bit scale bytes were accepted")


def test_alu_rejects_invalid_forced_commands_and_grpo_shapes():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    alu = TrainableScratchpadALU(16, n_slots=4)
    hidden = torch.randn(2, 16)
    registers = torch.zeros(2, 4, dtype=torch.float64)
    valid = torch.ones(2, 4, dtype=torch.bool)
    for command in ((99, 0, 1, 2), (0, 0, 9, 2), (0, 0, 1)):
        try:
            alu.step(hidden, registers, valid, forced_cmd=command)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid forced ALU action was accepted")
    try:
        alu.grpo_loss(torch.zeros(2), torch.zeros(3), torch.ones(2))
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched GRPO vectors were accepted")


def test_model_normalizes_external_alu_registers_to_model_device():
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    ids = torch.randint(0, 24, (1, 3))
    registers = torch.zeros(1, 32, dtype=torch.float64)
    valid = torch.zeros(1, 32, dtype=torch.bool)
    registers[0, 0], registers[0, 1] = 2.0, 7.0
    valid[0, 0] = valid[0, 1] = True
    result = model(
        ids, run_alu=True, alu_registers=registers, alu_valid=valid,
        alu_command=(0, 0, 1, 3),
    )
    assert result["states"]["alu_registers"].device == ids.device
    assert float(result["states"]["alu_registers"][0, 3]) == 9.0



def test_atomic_checkpoint_restores_model_optimizer_scheduler_healer_and_rng(tmp_path):
    import random
    import numpy as np
    from qmini_ldl_v5_complete import (
        AutoHealCircuitBreaker,
        FisherSleepConsolidator,
        load_ldl_checkpoint,
        save_ldl_checkpoint,
    )

    torch.manual_seed(107)
    random.seed(107)
    np.random.seed(107)
    model = nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    (model(torch.ones(2, 4)).square().mean()).backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    healer = AutoHealCircuitBreaker(model, optimizer, warmup=1, max_skips=2)
    healer.check_and_heal(model, optimizer, 0.5, 1.0)
    consolidator = FisherSleepConsolidator(model)
    for parameter in model.parameters():
        consolidator.fisher[id(parameter)].fill_(0.25)
        consolidator.residual[id(parameter)].fill_(0.125)

    expected_model = {k: v.clone() for k, v in model.state_dict().items()}
    expected_optimizer = optimizer.state_dict()
    expected_lr = optimizer.param_groups[0]["lr"]
    expected_scheduler = scheduler.state_dict()
    path = tmp_path / "resume" / "checkpoint.pt"
    saved = save_ldl_checkpoint(
        path, model, optimizer, scheduler, healer,
        step=1234, metadata={"run": "cpu-smoke", "epoch": 7},
        consolidator=consolidator,
    )
    assert saved["bytes"] > 0 and saved["step"] == 1234

    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(4)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)
    (model(torch.full((2, 4), 2.0)).sum()).backward()
    optimizer.step()
    scheduler.step()

    clone = nn.Linear(4, 3)
    clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=0.2)
    clone_scheduler = torch.optim.lr_scheduler.StepLR(
        clone_optimizer, step_size=1, gamma=0.1
    )
    clone_healer = AutoHealCircuitBreaker(clone, clone_optimizer)
    clone_consolidator = FisherSleepConsolidator(clone)
    restored = load_ldl_checkpoint(
        path, clone, clone_optimizer, clone_scheduler, clone_healer,
        consolidator=clone_consolidator,
    )
    assert restored["step"] == 1234
    assert restored["metadata"] == {"run": "cpu-smoke", "epoch": 7}
    # Loading into the clone must restore the saved LR. The original
    # optimizer was advanced after saving and must remain untouched.
    assert optimizer.param_groups[0]["lr"] == expected_lr * 0.5
    assert clone_optimizer.param_groups[0]["lr"] == expected_lr
    assert clone_scheduler.state_dict() == expected_scheduler
    assert clone_healer.steps == healer.steps
    original_named = dict(model.named_parameters())
    for name, parameter in clone.named_parameters():
        original = original_named[name]
        assert torch.equal(
            clone_consolidator.fisher[id(parameter)],
            consolidator.fisher[id(original)],
        )
        assert torch.equal(
            clone_consolidator.residual[id(parameter)],
            consolidator.residual[id(original)],
        )
    for key, value in expected_model.items():
        assert torch.equal(clone.state_dict()[key], value)
    assert all(len(clone_optimizer.state[p]) > 0 for p in clone.parameters())

    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(4), expected_torch)


def test_checkpoint_loader_rejects_wrong_format(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"format": "not-qmini", "version": 1, "step": 0, "model": {}}, path)
    model = nn.Linear(2, 2)
    try:
        from qmini_ldl_v5_complete import load_ldl_checkpoint
        load_ldl_checkpoint(path, model)
    except ValueError as exc:
        assert "format" in str(exc)
    else:
        raise AssertionError("Wrong checkpoint format was accepted")



def test_train_stream_consumes_all_batches_without_hidden_step_cap(tmp_path):
    from qmini_ldl_v5_complete import QMiniLDLv5, load_ldl_checkpoint, train_stream

    torch.manual_seed(109)
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    batches = []
    for _ in range(3):
        ids = torch.randint(0, 24, (1, 4))
        labels = torch.randint(0, 24, (1, 4))
        batches.append({"input_ids": ids, "targets": labels})
    checkpoint = tmp_path / "stream" / "latest.pt"
    result = train_stream(
        model, optimizer, batches, start_step=6, max_steps=None,
        scheduler=scheduler, checkpoint_path=checkpoint, checkpoint_every=2,
        checkpoint_metadata={"job": "no-hidden-limit"},
    )
    assert result["step"] == 9
    assert result["processed_batches"] == 3
    assert result["successful_updates"] == 3
    assert result["last_metrics"]["updated"] is True

    clone = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=0.1)
    restored = load_ldl_checkpoint(checkpoint, clone, clone_optimizer)
    assert restored["step"] == 9
    assert restored["metadata"]["job"] == "no-hidden-limit"


def test_train_stream_honors_only_caller_selected_step_limit():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_stream

    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [
        (torch.randint(0, 20, (1, 3)), torch.randint(0, 20, (1, 3)))
        for _ in range(5)
    ]
    result = train_stream(
        model, optimizer, batches, start_step=40, max_steps=2
    )
    assert result["step"] == 42
    assert result["processed_batches"] == 2



def test_train_stream_carries_detached_recurrent_states_and_checkpoints_them(tmp_path):
    from qmini_ldl_v5_complete import (
        QMiniLDLv5,
        load_ldl_checkpoint,
        train_stream,
    )

    torch.manual_seed(113)
    model = QMiniLDLv5(
        vocab_size=28, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    chunks = []
    for _ in range(2):
        ids = torch.randint(0, 28, (1, 4))
        labels = torch.randint(0, 28, (1, 4))
        eos = torch.zeros_like(ids, dtype=torch.bool)
        chunks.append({"input_ids": ids, "targets": labels, "eos_mask": eos})
    checkpoint = tmp_path / "stateful" / "training.pt"
    result = train_stream(
        model, optimizer, chunks, max_steps=None, carry_states=True,
        checkpoint_path=checkpoint, checkpoint_every=1,
    )
    assert result["step"] == 2
    assert set(result["final_states"]) >= {"memory", "induction", "router_loads"}
    assert all(not tensor.requires_grad for tensor in result["final_states"]["memory"].values())
    clone = QMiniLDLv5(
        vocab_size=28, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=0.1)
    restored = load_ldl_checkpoint(checkpoint, clone, clone_optimizer)
    assert set(restored["stream_states"]) >= {"memory", "induction", "router_loads"}
    assert restored["stream_states"]["memory"]["banks"].device == next(clone.parameters()).device
    next_batch = {
        "input_ids": torch.randint(0, 28, (1, 4)),
        "targets": torch.randint(0, 28, (1, 4)),
    }
    resumed = train_stream(
        clone, clone_optimizer, [next_batch],
        start_step=restored["step"], carry_states=True,
        initial_states=restored["stream_states"],
        checkpoint_path=checkpoint, checkpoint_every=1,
    )
    assert resumed["step"] == 3
    assert set(resumed["final_states"]) >= {"memory", "induction", "router_loads"}



def test_model_wide_fisher_sleep_consolidates_named_5sym_weights():
    from qmini_ldl_v5_complete import (
        FisherSleepConsolidator,
        GroupLiquidLinear,
    )

    torch.manual_seed(127)
    model = nn.Sequential(GroupLiquidLinear(64, 32, group_size=32))
    consolidator = FisherSleepConsolidator(model)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.02)
    consolidator.accumulate_fisher(model, decay=0.8)
    original_weight = model[0].weight.detach().clone()
    original_bias = model[0].bias.detach().clone()
    # Sleep consolidation is intentionally limited to quantized matrix
    # weights. Non-quantized parameters such as bias remain unchanged.
    new_gradients = {
        "0.weight": torch.full_like(model[0].weight, -3.0),
    }
    result = consolidator.sleep_consolidate(
        model, new_gradients, lr_sleep=0.03, lambda_f=1e-3
    )
    assert result["visited_matrices"] == 1
    assert result["committed_elements"] > 0
    assert not torch.equal(original_weight, model[0].weight)
    assert torch.equal(original_bias, model[0].bias)
    assert torch.isfinite(model[0].weight).all()
    try:
        consolidator.sleep_consolidate(
            model, {"0.bias": torch.ones_like(model[0].bias)}
        )
    except ValueError as exc:
        assert "non-quantized or unknown" in str(exc)
    else:
        raise AssertionError("Unknown Fisher sleep parameter name was silently ignored")



def test_checkpoint_shape_mismatch_is_rejected_before_model_mutation(tmp_path):
    from qmini_ldl_v5_complete import load_ldl_checkpoint, save_ldl_checkpoint

    source = nn.Linear(4, 3)
    target = nn.Linear(5, 3)
    path = tmp_path / "shape-mismatch.pt"
    save_ldl_checkpoint(path, source, step=4)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    try:
        load_ldl_checkpoint(path, target, strict=False)
    except ValueError as exc:
        assert "shape/type mismatch" in str(exc)
    else:
        raise AssertionError("Mismatched parameter shape was accepted")
    for name, value in before.items():
        assert torch.equal(target.state_dict()[name], value)


def test_checkpoint_restore_rng_false_preserves_current_random_stream(tmp_path):
    from qmini_ldl_v5_complete import load_ldl_checkpoint, save_ldl_checkpoint
    import random
    import numpy as np

    model = nn.Linear(3, 2)
    path = tmp_path / "rng-opt-out.pt"
    save_ldl_checkpoint(path, model, step=2)

    torch.manual_seed(131)
    random.seed(131)
    np.random.seed(131)
    model2 = nn.Linear(3, 2)
    # Capture the stream AFTER model construction, since constructing the
    # destination model legitimately consumes PyTorch RNG values.
    torch_state = torch.get_rng_state()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    expected_torch = torch.rand(5)
    expected_python = random.random()
    expected_numpy = float(np.random.random())

    torch.set_rng_state(torch_state)
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    load_ldl_checkpoint(path, model2, restore_rng=False)
    assert torch.equal(torch.rand(5), expected_torch)
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy



def test_circuit_breaker_snapshot_is_post_optimizer_commit():
    import copy
    from qmini_ldl_v5_complete import AutoHealCircuitBreaker

    torch.manual_seed(137)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    healer = AutoHealCircuitBreaker(model, optimizer, warmup=0, max_skips=1)

    (model(torch.ones(1, 3)).square().mean()).backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    assert healer.check_and_heal(model, optimizer, 0.5, grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    healer.commit_healthy_state(model, optimizer)
    committed_model = {name: p.detach().clone() for name, p in model.named_parameters()}
    committed_optimizer = copy.deepcopy(optimizer.state_dict())

    (model(torch.full((1, 3), 4.0)).sum()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert healer.check_and_heal(model, optimizer, float("nan"), float("inf")) is False

    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, committed_model[name])
    for group, saved_group in zip(optimizer.param_groups, committed_optimizer["param_groups"]):
        assert group["lr"] == saved_group["lr"] * 0.5
    for parameter, saved_state in zip(model.parameters(), committed_optimizer["state"].values()):
        for key, saved_value in saved_state.items():
            current = optimizer.state[parameter][key]
            if torch.is_tensor(saved_value):
                assert torch.equal(current.cpu(), saved_value.cpu())
            else:
                assert current == saved_value



def test_train_step_collects_fisher_only_after_accepted_update():
    from qmini_ldl_v5_complete import (
        AutoHealCircuitBreaker,
        FisherSleepConsolidator,
        QMiniLDLv5,
        train_one_batch,
    )

    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    consolidator = FisherSleepConsolidator(model)
    healer = AutoHealCircuitBreaker(
        model, optimizer, z_thresh=1e-12, warmup=0, max_skips=1
    )
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.randint(0, 20, (1, 4))
    skipped = train_one_batch(
        model, optimizer, ids, labels,
        healer=healer, consolidator=consolidator,
    )
    assert skipped["updated"] is False
    assert all(torch.count_nonzero(value) == 0 for value in consolidator.fisher.values())

    healer.z_thresh = 1e9
    accepted = train_one_batch(
        model, optimizer, ids, labels,
        healer=healer, consolidator=consolidator,
    )
    assert accepted["updated"] is True
    assert any(torch.count_nonzero(value) > 0 for value in consolidator.fisher.values())



def test_model_rejects_invalid_configuration_and_sequence_shapes():
    for kwargs in (
        {"vocab_size": 1, "d_model": 16, "d_hidden": 32},
        {"vocab_size": 16, "d_model": 15, "d_hidden": 32},
        {"vocab_size": 16, "d_model": 16, "d_hidden": 0},
        {"vocab_size": 16, "d_model": 16, "d_hidden": 32, "max_loops": 0},
    ):
        try:
            QMiniLDLv5(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid model configuration was accepted")

    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    ids = torch.randint(0, 16, (2, 4))
    for call in (
        lambda: model(ids, targets=torch.zeros(2, 3, dtype=torch.long)),
        lambda: model(ids, eos_mask=torch.zeros(2, 3, dtype=torch.bool)),
        lambda: model(ids, n_loops=0),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid sequence shape or loop count was accepted")


def test_mtp_decoder_rejects_nonfinite_or_nonpositive_temperature():
    from qmini_ldl_v5_complete import LosslessMTPSpeculativeDecoder

    decoder = LosslessMTPSpeculativeDecoder()
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    ).eval()
    token = torch.tensor([[2]])
    for temperature in (0.0, -1.0, float("nan"), float("inf")):
        try:
            decoder.step(model, token, temperature=temperature)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid decoding temperature was accepted")



def test_causal_sinkhorn_router_resets_row_history_at_eos():
    from qmini_ldl_v5_complete import CausalSinkhornRouter

    torch.manual_seed(149)
    router = CausalSinkhornRouter(
        d_model=20, n_experts=4, top_k=2, rho=0.9, sinkhorn_iters=5
    ).eval()
    x = torch.randn(3, 8, 20)
    skewed_state = torch.tensor([
        [0.97, 0.01, 0.01, 0.01],
        [0.01, 0.97, 0.01, 0.01],
        [0.01, 0.01, 0.97, 0.01],
    ])
    eos = torch.zeros(3, 8, dtype=torch.bool)
    eos[:, 0] = True
    idx_reset, weight_reset, state_reset = router(
        x, initial_load=skewed_state, eos_mask=eos, return_state=True
    )
    idx_base, weight_base, state_base = router(
        x, initial_load=None, eos_mask=eos, return_state=True
    )
    assert torch.equal(idx_reset, idx_base)
    assert torch.allclose(weight_reset, weight_base, atol=1e-7)
    assert torch.allclose(state_reset, state_base, atol=1e-7)

    # Resetting one row in the middle cannot perturb another row's load history.
    eos_middle = torch.zeros(3, 8, dtype=torch.bool)
    eos_middle[1, 4] = True
    _, _, mixed_state = router(x, initial_load=skewed_state, eos_mask=eos_middle, return_state=True)
    _, _, untouched_state = router(x, initial_load=skewed_state, return_state=True)
    assert torch.allclose(mixed_state[0], untouched_state[0], atol=1e-7)
    assert torch.allclose(mixed_state[2], untouched_state[2], atol=1e-7)



def test_pondernet_early_exit_reduces_eval_loops_but_not_training_unroll():
    torch.manual_seed(157)
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=4, chunk_size=2,
    ).eval()
    with torch.no_grad():
        model.halt.weight.zero_()
        model.halt.bias.fill_(2.1972246)  # sigmoid ~= 0.9; residual mass ~= 0.1
    ids = torch.randint(0, 24, (2, 5))
    with torch.no_grad():
        early = model(ids, early_exit=True, halt_threshold=0.89)
        one_step = model(ids, early_exit=False, n_loops=1)
        full = model(ids, early_exit=False, n_loops=4)
    assert early["ponder_steps"] == 1
    assert len(early["states"]["router_loads"]) == 1
    assert early["ponder_probs"].shape[0] == 2
    # The early-exit residual probability is assigned to the same terminal
    # state, so its weighted mixture must equal the one-loop result.
    assert torch.allclose(early["h_final"], one_step["h_final"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        early["ponder_probs"].sum(dim=0),
        torch.ones_like(early["ponder_probs"][0]),
        atol=1e-6,
    )
    assert full["ponder_steps"] == 4

    model.train()
    training = model(ids, targets=torch.randint(0, 24, ids.shape), early_exit=True)
    assert training["ponder_steps"] == 2
    assert len(training["states"]["router_loads"]) == 2


def test_pondernet_rejects_invalid_halt_threshold():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=2, chunk_size=2,
    )
    ids = torch.randint(0, 16, (1, 3))
    for threshold in (0.0, -0.1, 1.1, float("nan"), float("inf")):
        try:
            model(ids, early_exit=True, halt_threshold=threshold)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid PonderNet halt threshold was accepted")



def test_zame_scans_reject_incompatible_tensor_and_state_shapes():
    from qmini_ldl_v5_complete import (
        chunkwise_symplectic_zame,
        sequential_symplectic_zame,
    )

    batch, heads, steps, dk, dv = 2, 1, 5, 8, 6
    q = torch.randn(batch, heads, steps, dk)
    k = torch.randn_like(q)
    v = torch.randn(batch, heads, steps, dv)
    alpha = torch.full((batch, heads, steps, dk // 2), 0.9)
    beta = torch.ones(batch, heads, steps)
    theta = torch.zeros_like(alpha)
    calls = (
        lambda: sequential_symplectic_zame(
            q, k[:, :, :-1], v, alpha, beta, theta
        ),
        lambda: sequential_symplectic_zame(
            q, k, v, alpha[:, :, :, :-1], beta, theta
        ),
        lambda: chunkwise_symplectic_zame(
            q, k, v, alpha, beta, theta,
            state=torch.zeros(batch, heads, dv, dk + 2),
        ),
        lambda: chunkwise_symplectic_zame(
            q, k, v, alpha, beta, theta, chunk_size=1.5
        ),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid ZAME input contract was accepted")



def test_alu_rule_trace_requires_valid_registers_and_four_targets():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    alu = TrainableScratchpadALU(16, n_slots=4)
    hidden = torch.randn(2, 16)
    invalid = torch.zeros(2, 4, dtype=torch.bool)
    targets = (
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
    )
    try:
        alu.rule_trace_loss(hidden, invalid, targets)
    except ValueError as exc:
        assert "initialized registers" in str(exc)
    else:
        raise AssertionError("Invalid ALU trace registers were accepted")
    valid = invalid.clone()
    valid[:, 0] = valid[:, 1] = True
    loss = alu.rule_trace_loss(hidden, valid, targets)
    assert torch.isfinite(loss)
    try:
        alu.rule_trace_loss(hidden, valid, targets[:3])
    except ValueError as exc:
        assert "four targets" in str(exc)
    else:
        raise AssertionError("Incomplete ALU action trace was accepted")



def test_eos_resets_persistent_alu_registers_even_without_alu_execution():
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    ).eval()
    ids = torch.randint(0, 24, (1, 3))
    registers = torch.zeros(1, 32, dtype=torch.float64)
    valid = torch.zeros(1, 32, dtype=torch.bool)
    registers[0, 0] = 13.0
    valid[0, 0] = True
    with torch.no_grad():
        first = model(
            ids, run_alu=True, alu_registers=registers, alu_valid=valid,
            alu_command=(0, 0, 0, 1),
        )
        assert bool(first["states"]["alu_valid"][0, 1])
        eos = torch.zeros(1, 1, dtype=torch.bool)
        eos[:, 0] = True
        reset = model(
            ids[:, :1], states=first["states"], eos_mask=eos, run_alu=False,
        )
    assert not reset["states"]["alu_valid"].any()
    assert torch.count_nonzero(reset["states"]["alu_registers"]) == 0



def test_rejected_stream_training_step_does_not_advance_recurrent_state():
    from qmini_ldl_v5_complete import AutoHealCircuitBreaker, QMiniLDLv5, train_stream

    torch.manual_seed(163)
    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=2, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.randint(0, 20, (1, 4))
    with torch.no_grad():
        initial = model(ids, n_loops=2)["states"]
    healer = AutoHealCircuitBreaker(
        model, optimizer, z_thresh=1e-12, warmup=0, max_skips=1
    )
    result = train_stream(
        model, optimizer, [{"input_ids": ids, "targets": labels}],
        carry_states=True, initial_states=initial, healer=healer,
    )
    assert result["successful_updates"] == 0
    assert result["final_states"] is not None

    def assert_same_tree(left, right):
        assert type(left) is type(right)
        if torch.is_tensor(left):
            assert torch.equal(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                assert_same_tree(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                assert_same_tree(a, b)
        else:
            assert left == right

    assert_same_tree(result["final_states"], initial)



def test_qma6_loader_rejects_group_size_or_quantized_layer_mismatch(tmp_path):
    from qmini_ldl_v5_complete import (
        GroupLiquidLinear,
        load_qma_into_model,
        save_qma_v2,
    )

    source = nn.Sequential(
        GroupLiquidLinear(64, 32, bias=True, group_size=64),
        nn.Linear(32, 8),
    )
    archive = tmp_path / "architecture.qma"
    save_qma_v2(archive, source)

    wrong_group = nn.Sequential(
        GroupLiquidLinear(64, 32, bias=True, group_size=32),
        nn.Linear(32, 8),
    )
    plain_linear = nn.Sequential(
        nn.Linear(64, 32, bias=True),
        nn.Linear(32, 8),
    )
    for model in (wrong_group, plain_linear):
        try:
            load_qma_into_model(model, archive, strict=False)
        except ValueError as exc:
            assert "quantized layer names/group sizes" in str(exc)
        else:
            raise AssertionError("QMA6 archive was loaded into incompatible quantized architecture")



def test_alu_sqrt_is_unary_and_forced_commands_require_integer_ids():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    alu = TrainableScratchpadALU(12, n_slots=4)
    hidden = torch.randn(1, 12)
    registers = torch.zeros(1, 4, dtype=torch.float64)
    valid = torch.zeros(1, 4, dtype=torch.bool)
    registers[0, 0] = 81.0
    valid[0, 0] = True
    result = alu.step(
        hidden, registers, valid, forced_cmd=(6, 0, 3, 2)
    )
    assert result["valid_result"].tolist() == [True]
    assert float(result["value"][0]) == 9.0
    assert bool(result["valid"][0, 2])
    try:
        alu.step(hidden, registers, valid, forced_cmd=(1.5, 0, 0, 1))
    except ValueError as exc:
        assert "must be integers" in str(exc)
    else:
        raise AssertionError("Floating-point forced command id was accepted")


def test_alu_sqrt_rule_trace_does_not_require_second_register():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    alu = TrainableScratchpadALU(12, n_slots=4)
    hidden = torch.randn(1, 12, requires_grad=True)
    valid = torch.tensor([[True, False, False, False]])
    trace = (
        torch.tensor([6]),  # SQRT
        torch.tensor([0]),
        torch.tensor([3]),  # unused source for unary operation
        torch.tensor([2]),
    )
    loss = alu.rule_trace_loss(hidden, valid, trace)
    assert torch.isfinite(loss)
    loss.backward()
    assert alu.op.weight.grad is not None


def test_alu_binary_rule_trace_rejects_uninitialized_second_source():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    alu = TrainableScratchpadALU(12, n_slots=4)
    hidden = torch.randn(1, 12)
    valid = torch.tensor([[True, False, False, False]])
    trace = (
        torch.tensor([0]),  # ADD
        torch.tensor([0]),
        torch.tensor([1]),
        torch.tensor([2]),
    )
    try:
        alu.rule_trace_loss(hidden, valid, trace)
    except ValueError as exc:
        assert "uninitialized source register" in str(exc)
    else:
        raise AssertionError("Binary ALU trace with invalid source was accepted")


def test_grpo_rejects_nonfinite_rewards_and_probabilities():
    from qmini_ldl_v5_complete import TrainableScratchpadALU

    calls = (
        lambda: TrainableScratchpadALU.grpo_loss(
            torch.tensor([0.0, float("nan")]), torch.zeros(2), torch.ones(2)
        ),
        lambda: TrainableScratchpadALU.grpo_loss(
            torch.zeros(2), torch.zeros(2), torch.tensor([1.0, float("inf")])
        ),
        lambda: TrainableScratchpadALU.grpo_loss(
            torch.zeros(2), torch.zeros(2), torch.ones(2), clip=float("nan")
        ),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Non-finite GRPO input was accepted")



def test_train_stream_respects_caller_selected_recurrent_loop_count():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_stream

    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=4, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.randint(0, 20, (1, 4))
    result = train_stream(
        model, optimizer, [(ids, labels)], n_loops=1,
        carry_states=True,
    )
    assert len(result["final_states"]["router_loads"]) == 1
    try:
        train_stream(model, optimizer, [(ids, labels)], n_loops=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Non-integer recurrent loop count was accepted")



def test_recurrent_memory_state_mapping_rejects_missing_and_mismatched_tensors():
    from qmini_ldl_v5_complete import InductionCopyCircuit, ZAME6Memory

    memory = ZAME6Memory(16, n_banks=2, top_banks=1, n_slots=4)
    x = torch.randn(1, 3, 16)
    _, memory_state = memory(x)
    missing = dict(memory_state)
    missing.pop("epi_k")
    try:
        memory(x, state=missing)
    except ValueError as exc:
        assert "state keys differ" in str(exc)
    else:
        raise AssertionError("Incomplete ZAME state was accepted")

    wrong_shape = dict(memory_state)
    wrong_shape["banks"] = torch.zeros(1, 1, 2, 16)
    try:
        memory(x, state=wrong_shape)
    except ValueError as exc:
        assert "shape/type mismatch" in str(exc)
    else:
        raise AssertionError("Mismatched ZAME state tensor was accepted")

    induction = InductionCopyCircuit(16, n_slots=4)
    _, induction_state = induction(x)
    wrong_cursor = dict(induction_state)
    wrong_cursor["cursor"] = torch.zeros(2, dtype=torch.long)
    try:
        induction(x, state=wrong_cursor)
    except ValueError as exc:
        assert "shape/type mismatch" in str(exc)
    else:
        raise AssertionError("Mismatched induction state was accepted")


def test_router_rejects_nonfinite_negative_or_empty_load_state():
    from qmini_ldl_v5_complete import CausalSinkhornRouter

    router = CausalSinkhornRouter(12, n_experts=4, top_k=2).eval()
    x = torch.randn(2, 3, 12)
    for invalid in (
        torch.tensor([[float("nan"), 0.3, 0.3, 0.4]] * 2),
        torch.tensor([[-0.1, 0.5, 0.3, 0.3]] * 2),
        torch.zeros(2, 4),
    ):
        try:
            router(x, initial_load=invalid)
        except ValueError as exc:
            assert "initial_load" in str(exc)
        else:
            raise AssertionError("Invalid router load state was accepted")


def test_model_rejects_partial_persistent_alu_state():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    ids = torch.randint(0, 16, (1, 3))
    incomplete = {"alu_registers": torch.zeros(1, 32, dtype=torch.float64)}
    try:
        model(ids, states=incomplete)
    except ValueError as exc:
        assert "both registers and valid mask" in str(exc)
    else:
        raise AssertionError("Partial ALU state was accepted")
    try:
        model(ids, alu_registers=torch.zeros(1, 32, dtype=torch.float64))
    except ValueError as exc:
        assert "provide both registers and valid mask" in str(exc)
    else:
        raise AssertionError("Partial explicit ALU input was accepted")



def test_qma6_export_rejects_nonfinite_weights_without_replacing_existing_file(tmp_path):
    from qmini_ldl_v5_complete import save_qma_v2

    model = nn.Linear(4, 3)
    path = tmp_path / "safe-export.qma"
    path.write_bytes(b"previous-valid-artifact")
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    try:
        save_qma_v2(path, model)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Non-finite QMA6 weights were accepted")
    assert path.read_bytes() == b"previous-valid-artifact"


def test_qma6_export_requires_bytes_like_tokenizer_and_json_config_type(tmp_path):
    from qmini_ldl_v5_complete import save_qma_v2

    model = nn.Linear(4, 3)
    for kwargs in (
        {"tokenizer_bytes": "not-bytes"},
        {"config": ["not", "a", "mapping"]},
    ):
        try:
            save_qma_v2(tmp_path / "bad.qma", model, **kwargs)
        except TypeError:
            pass
        else:
            raise AssertionError("Invalid QMA6 metadata type was accepted")



def test_healer_rollback_snapshot_tracks_scheduler_updated_learning_rate():
    from qmini_ldl_v5_complete import AutoHealCircuitBreaker, QMiniLDLv5, train_stream

    torch.manual_seed(173)
    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    healer = AutoHealCircuitBreaker(
        model, optimizer, z_thresh=1e9, warmup=0, max_skips=1
    )
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.randint(0, 20, (1, 4))
    accepted = train_stream(
        model, optimizer, [(ids, labels)],
        scheduler=scheduler, healer=healer,
    )
    assert accepted["successful_updates"] == 1
    assert optimizer.param_groups[0]["lr"] == 0.005
    assert healer.snapshot_optimizer["param_groups"][0]["lr"] == 0.005

    healer.z_thresh = -1e9
    rejected = train_stream(
        model, optimizer, [(ids, labels)],
        scheduler=scheduler, healer=healer,
    )
    assert rejected["successful_updates"] == 0
    assert rejected["step"] == 1
    assert optimizer.param_groups[0]["lr"] == 0.0025



def test_ponder_distribution_rejects_out_of_range_or_nonfinite_halting_probabilities():
    from qmini_ldl_v5_complete import ponder_exit_distribution

    valid = torch.tensor([[0.0, 1.0], [0.5, 0.5]])
    probabilities, kl = ponder_exit_distribution(valid)
    assert torch.isfinite(probabilities).all()
    assert torch.isfinite(kl)
    invalid_values = (
        torch.tensor([[float("nan")], [0.5]]),
        torch.tensor([[float("inf")], [0.5]]),
        torch.tensor([[-0.01], [0.5]]),
        torch.tensor([[1.01], [0.5]]),
    )
    for value in invalid_values:
        try:
            ponder_exit_distribution(value)
        except ValueError as exc:
            assert "halting probabilities" in str(exc)
        else:
            raise AssertionError("Invalid PonderNet probability was accepted")



def test_standalone_module_constructors_reject_invalid_dimensions_and_sparsity():
    from qmini_ldl_v5_complete import (
        CausalSinkhornRouter,
        GlobalWorkspaceBridge,
        ManifoldHyperConnection,
        PortHamiltonianField,
        PyramidalDendriticSparseFFN,
    )

    bad_constructors = (
        lambda: CausalSinkhornRouter(0),
        lambda: ManifoldHyperConnection(16, streams=0),
        lambda: PortHamiltonianField(16, rank=0),
        lambda: GlobalWorkspaceBridge(16, max_modules=0),
        lambda: PyramidalDendriticSparseFFN(16, 32, sparsity=1.2),
        lambda: PyramidalDendriticSparseFFN(16, 0, sparsity=0.5),
    )
    for constructor in bad_constructors:
        try:
            constructor()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid standalone module configuration was accepted")



def test_mhc_sheaf_workspace_and_hamiltonian_reject_bad_tensor_shapes():
    from qmini_ldl_v5_complete import (
        CellularSheafConsistency,
        GlobalWorkspaceBridge,
        ManifoldHyperConnection,
        PortHamiltonianField,
    )

    modules = ManifoldHyperConnection(16)
    sheaf = CellularSheafConsistency(16)
    workspace = GlobalWorkspaceBridge(16)
    field = PortHamiltonianField(16)
    bad_calls = (
        lambda: modules(torch.randn(2, 4, 3, 15)),
        lambda: sheaf(torch.randn(2, 4, 3, 15)),
        lambda: workspace([torch.randn(2, 4, 16), torch.randn(2, 5, 16)]),
        lambda: workspace(torch.randn(2, 4, 16)),
        lambda: field(torch.randn(2, 4, 15), torch.randn(2, 4, 16)),
    )
    for call in bad_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid module tensor shapes were accepted")



def test_workspace_and_dendritic_ffn_reject_invalid_stream_types_and_context():
    from qmini_ldl_v5_complete import GlobalWorkspaceBridge, PyramidalDendriticSparseFFN

    workspace = GlobalWorkspaceBridge(16)
    ffn = PyramidalDendriticSparseFFN(16, 32)
    calls = (
        lambda: workspace([torch.randn(2, 4, 16), 5]),
        lambda: ffn(torch.randn(2, 4, 16), context=torch.randn(2, 3, 16)),
        lambda: ffn(torch.randn(2, 4, 15)),
        lambda: PyramidalDendriticSparseFFN(16, 32, sparsity=float("nan")),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid workspace or dendritic FFN input was accepted")



def test_full_ldl_model_qma6_export_import_matches_quantized_module_manifest(tmp_path):
    from qmini_ldl_v5_complete import (
        QMiniLDLv5,
        load_qma_into_model,
        load_qma_v2,
        save_qma_v2,
    )

    torch.manual_seed(181)
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    path = tmp_path / "ldl-reference.qma"
    stats = save_qma_v2(path, model, config={"preset": "unit-test"})
    header, state, tokenizer = load_qma_v2(path)
    assert stats["q5_params"] > 0
    assert tokenizer == b""
    assert len([item for item in header["tensors"] if item["kind"] == "q5_g64_ld6"]) > 10

    clone = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    loaded_header, loaded_tokenizer = load_qma_into_model(clone, path)
    assert loaded_header["config"] == {"preset": "unit-test"}
    assert loaded_tokenizer == b""
    assert set(state) == set(clone.state_dict())
    with torch.no_grad():
        output = clone(torch.randint(0, 24, (1, 4)))
    assert torch.isfinite(output["logits"]).all()


def test_qma6_quantizer_uses_codec_representable_scales_and_roundtrips_extreme_groups(tmp_path):
    from qmini_ldl_v5_complete import (
        GroupLiquidLinear,
        load_qma_v2,
        quantize_5sym_group64,
        save_qma_v2,
    )

    layer = GroupLiquidLinear(128, 2, bias=False, group_size=64)
    crafted = torch.empty_like(layer.weight)
    crafted[0] = torch.linspace(-1000.0, 1000.0, 128)
    crafted[1] = torch.linspace(-1e-6, 1e-6, 128)
    with torch.no_grad():
        layer.weight.copy_(crafted)

    expected, _codes, scales = quantize_5sym_group64(layer.weight, group_size=64)
    assert torch.isfinite(scales).all()
    assert float(scales.min()) >= 2.0 ** -12
    assert float(scales.max()) <= 14.0

    archive = tmp_path / "scale-roundtrip.qma"
    save_qma_v2(archive, layer)
    _header, state, _tokenizer = load_qma_v2(archive)
    assert torch.equal(state["weight"], expected.float())


def test_qma6_loader_rejects_declared_zlib_expansion_mismatch(tmp_path):
    import json
    import struct
    import zlib
    from qmini_ldl_v5_complete import GroupLiquidLinear, save_qma_v2, load_qma_v2

    layer = GroupLiquidLinear(64, 8, bias=False)
    archive = tmp_path / "bounded-decompression.qma"
    save_qma_v2(archive, layer)
    raw = archive.read_bytes()
    header_len = struct.unpack("<I", raw[4:8])[0]
    header_start = 8
    header_end = header_start + header_len
    header = json.loads(raw[header_start:header_end].decode("utf-8"))
    header["body_byte_len"] = 1
    header_bytes = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    crc_bytes = raw[header_end:header_end + 4]
    payload = raw[header_end + 4:]
    archive.write_bytes(
        b"QMA6" + struct.pack("<I", len(header_bytes))
        + header_bytes + crc_bytes + payload
    )
    try:
        load_qma_v2(archive)
    except ValueError as exc:
        assert "declared body length" in str(exc) or "exceeds its declared body length" in str(exc)
    else:
        raise AssertionError("QMA6 loader accepted a compressed body larger than declared.")


def test_qma6_loader_rejects_oversized_header_before_json_parse(tmp_path):
    import struct
    from qmini_ldl_v5_complete import MAX_QMA_HEADER_BYTES, load_qma_v2

    archive = tmp_path / "oversized-header.qma"
    archive.write_bytes(
        b"QMA6" + struct.pack("<I", MAX_QMA_HEADER_BYTES + 1) + b"\\x00" * 4
    )
    try:
        load_qma_v2(archive)
    except ValueError as exc:
        assert "header length" in str(exc)
    else:
        raise AssertionError("QMA6 loader accepted an oversized header.")



def test_model_rejects_invalid_token_ids_targets_and_router_state_container():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    valid_ids = torch.randint(0, 16, (1, 3))
    bad_calls = (
        lambda: model(torch.tensor([[0.0, 1.0, 2.0]])),
        lambda: model(torch.tensor([[-1, 1, 2]], dtype=torch.long)),
        lambda: model(torch.tensor([[0, 1, 16]], dtype=torch.long)),
        lambda: model(valid_ids, targets=torch.tensor([[0, -1, 2]])),
        lambda: model(valid_ids, states={"router_loads": {"bad": "state"}}),
    )
    for call in bad_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid model input or recurrent state was accepted")


def test_model_accepts_ignore_index_targets_outside_vocabulary():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    ids = torch.randint(0, 16, (1, 4))
    targets = torch.tensor([[2, -100, 4, -100]])
    result = model(ids, targets=targets)
    assert torch.isfinite(result["loss"])



def test_model_persists_explicit_alu_register_initialization_without_execution():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    ).eval()
    ids = torch.randint(0, 16, (1, 3))
    registers = torch.zeros(1, 32, dtype=torch.float64)
    valid = torch.zeros(1, 32, dtype=torch.bool)
    registers[0, 5] = 123.0
    valid[0, 5] = True
    with torch.no_grad():
        result = model(
            ids, alu_registers=registers, alu_valid=valid, run_alu=False
        )
    assert torch.equal(result["states"]["alu_registers"], registers)
    assert torch.equal(result["states"]["alu_valid"], valid)



def test_model_rejects_malformed_per_loop_router_state():
    model = QMiniLDLv5(
        vocab_size=16, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=2, chunk_size=2,
    )
    ids = torch.randint(0, 16, (2, 3))
    malformed_states = (
        {"router_loads": [torch.ones(2, 3)]},
        {"router_loads": [torch.tensor([[float("nan")] * 4] * 2)]},
        {"router_loads": [torch.zeros(2, 4)]},
        {"router_loads": [torch.ones(2, 4), torch.ones(2, 4), torch.ones(2, 4)]},
    )
    for state in malformed_states:
        try:
            model(ids, states=state, n_loops=1)
        except ValueError as exc:
            assert "router_loads" in str(exc)
        else:
            raise AssertionError("Malformed per-loop router state was accepted")


def test_qma6_crc_protects_header_metadata_not_only_tensor_body(tmp_path):
    import json
    import struct
    from qmini_ldl_v5_complete import GroupLiquidLinear, load_qma_v2, save_qma_v2

    layer = GroupLiquidLinear(64, 8, bias=False)
    archive = tmp_path / "metadata-crc.qma"
    save_qma_v2(archive, layer, config={"k": 1})
    raw = archive.read_bytes()
    header_len = struct.unpack("<I", raw[4:8])[0]
    header_start, header_end = 8, 8 + header_len
    header = json.loads(raw[header_start:header_end].decode("utf-8"))
    header["config"]["k"] = 2  # same encoded length; preserve body and saved CRC
    tampered_header = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    assert len(tampered_header) == header_len
    archive.write_bytes(
        b"QMA6" + struct.pack("<I", len(tampered_header))
        + tampered_header + raw[header_end:]
    )
    try:
        load_qma_v2(archive)
    except ValueError as exc:
        assert "CRC32 checksum mismatch" in str(exc)
    else:
        raise AssertionError("QMA6 loader accepted tampered tensor configuration metadata.")



def test_all_padding_train_batch_skips_adamw_decay_momentum_and_router_updates():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_one_batch

    torch.manual_seed(191)
    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.02, weight_decay=0.5
    )
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.randint(0, 20, (1, 4))
    first = train_one_batch(model, optimizer, ids, labels)
    assert first["updated"] is True
    before_model = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    before_optimizer = optimizer.state_dict()
    padded = torch.full_like(labels, -100)
    skipped = train_one_batch(model, optimizer, ids, padded)
    assert skipped["updated"] is False
    for name, value in model.state_dict().items():
        assert torch.equal(value, before_model[name])
    assert optimizer.state_dict()["param_groups"] == before_optimizer["param_groups"]


def test_train_batch_respects_custom_ignore_index_for_supervision_detection():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_one_batch

    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 20, (1, 4))
    labels = torch.full_like(ids, -1)
    skipped = train_one_batch(
        model, optimizer, ids, labels, ignore_index=-1
    )
    assert skipped["updated"] is False


def test_autoheal_rolls_back_nonfinite_post_optimizer_step_and_optimizer_state():
    from qmini_ldl_v5_complete import AutoHealCircuitBreaker, QMiniLDLv5, train_one_batch

    class CorruptingOptimizer(torch.optim.Optimizer):
        def __init__(self, params, lr=0.02):
            super().__init__(params, {"lr": lr})

        @torch.no_grad()
        def step(self):
            parameter = self.param_groups[0]["params"][0]
            parameter.fill_(float("inf"))
            self.state[parameter]["corrupt_state"] = torch.tensor(float("inf"))

    torch.manual_seed(1901)
    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = CorruptingOptimizer(model.parameters(), lr=0.02)
    healer = AutoHealCircuitBreaker(
        model, optimizer, z_thresh=1e9, warmup=100, max_skips=2
    )
    before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    ids = torch.randint(0, 20, (1, 5))
    labels = torch.randint(0, 20, (1, 5))

    result = train_one_batch(
        model, optimizer, ids, labels,
        healer=healer,
    )
    assert result["updated"] is False
    assert result["post_step_finite"] is False
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert len(optimizer.state) == 0
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])



def test_zero_advantage_grpo_batch_does_not_trigger_weight_decay():
    from qmini_ldl_v5_complete import QMiniLDLv5, train_one_batch

    torch.manual_seed(199)
    model = QMiniLDLv5(
        vocab_size=24, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.01, weight_decay=0.5
    )
    ids = torch.randint(0, 24, (2, 4))
    labels = torch.full_like(ids, -100)
    registers = torch.zeros(2, 32, dtype=torch.float64)
    valid = torch.zeros(2, 32, dtype=torch.bool)
    registers[:, 0], registers[:, 1] = 3.0, 4.0
    valid[:, 0] = valid[:, 1] = True
    with torch.no_grad():
        old_log_prob = model(
            ids, run_alu=True, alu_registers=registers, alu_valid=valid,
            alu_command=(2, 0, 1, 2),
        )["alu"]["log_prob"]
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    result = train_one_batch(
        model, optimizer, ids, labels,
        forward_kwargs={
            "run_alu": True,
            "alu_registers": registers,
            "alu_valid": valid,
            "alu_command": (2, 0, 1, 2),
            "alu_rewards": torch.tensor([1.0, 1.0]),
            "alu_old_log_prob": old_log_prob,
        },
    )
    assert result["updated"] is False
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])



def test_nonfinite_all_padding_batch_still_triggers_circuit_breaker_rollback():
    from qmini_ldl_v5_complete import AutoHealCircuitBreaker, QMiniLDLv5, train_one_batch

    torch.manual_seed(211)
    model = QMiniLDLv5(
        vocab_size=20, d_model=16, d_hidden=32, n_banks=2,
        top_banks=1, n_slots=4, max_loops=1, chunk_size=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    healer = AutoHealCircuitBreaker(model, optimizer, warmup=0, max_skips=1)
    with torch.no_grad():
        model.embedding.weight[0, 0] = float("nan")
    ids = torch.zeros(1, 4, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    result = train_one_batch(
        model, optimizer, ids, labels, healer=healer
    )
    assert result["updated"] is False
    assert torch.isfinite(model.embedding.weight).all()
    assert optimizer.param_groups[0]["lr"] == 0.005
