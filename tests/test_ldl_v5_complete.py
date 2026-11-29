from __future__ import annotations

import torch
import torch.nn as nn

from qmini_ldl_v5_complete import (
    AutoHealCircuitBreaker,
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
    assert torch.allclose(full, joined, atol=1e-6)
    assert torch.allclose(full_state["banks"], state["banks"], atol=1e-6)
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
    assert float(out["ce_loss"]) == 0.0
    assert float(out["z_loss"]) == 0.0
    assert float(out["mtp_loss"]) == 0.0
    assert float(out["loss"]) == 0.0
    out["loss"].backward()
