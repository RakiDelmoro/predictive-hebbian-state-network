"""Mechanism tests for PHSN v0.1 (section 15 of the spec).

Run with `python test_phsn.py` or `pytest test_phsn.py`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from phsn import PHSN, PHSNConfig, PHSNState, detach_state, positive_l2_normalize
from train_phsn import generate

VOCAB = 32
AUX_KEYS = {
    "pred_loss",
    "pred_error",
    "pred_error_active",
    "write_rate",
    "write_mass",
    "write_energy",
    "mean_gate",
    "y_nonzero",
    "memory_norm",
    "layer_memory_norms",
}


def make_model(seed: int = 0, **overrides) -> PHSN:
    torch.manual_seed(seed)
    settings = {"vocab_size": VOCAB, "n": 64, "d": 16, "layers": 2, **overrides}
    return PHSN(PHSNConfig(**settings))


def random_state(model: PHSN, batch: int, seed: int, memory: bool = True, activity: bool = True) -> PHSNState:
    """Deterministic random state; a flag zeroes one of the two tensors."""
    cfg = model.config
    gen = torch.Generator().manual_seed(seed)
    mem = torch.randn(cfg.layers, cfg.timescales, batch, cfg.n, cfg.d, generator=gen)
    act = torch.randn(cfg.layers, batch, cfg.n, generator=gen)
    return PHSNState(
        memory=mem if memory else torch.zeros_like(mem),
        activity=act if activity else torch.zeros_like(act),
    )


def tokens_of(batch: int, time: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, time), generator=gen)


def perturb(tokens: torch.Tensor, t: int) -> torch.Tensor:
    out = tokens.clone()
    out[:, t] = (out[:, t] + 1) % VOCAB
    return out


# Test 1 -------------------------------------------------------------------


def test_shapes():
    model = make_model(timescales=2, decay_init=(0.7, 0.97))
    cfg = model.config
    batch, time = 3, 5
    tokens = tokens_of(batch, time, seed=1)
    state = model.init_state(batch)
    before = (state.memory.clone(), state.activity.clone())

    logits, new_state, aux = model(tokens, state)

    assert logits.shape == (batch, time, VOCAB)
    assert new_state.memory.shape == (cfg.layers, cfg.timescales, batch, cfg.n, cfg.d)
    assert new_state.activity.shape == (cfg.layers, batch, cfg.n)
    assert aux is None
    # The input state is read, never mutated; the output is a new object.
    assert new_state is not state
    assert torch.equal(state.memory, before[0])
    assert torch.equal(state.activity, before[1])

    _, _, aux = model(tokens, state, return_aux=True)
    assert set(aux) == AUX_KEYS


# Test 2 -------------------------------------------------------------------


def test_gradient_flow():
    # Untied so lm_head and predictor are distinct tensors. Two timescales:
    # with one timescale softmax is constant and its gradient is exactly zero.
    model = make_model(timescales=2, decay_init=(0.7, 0.97), tie_embeddings=False, tie_predictor=False)
    batch, time = 2, 6
    tokens = tokens_of(batch, time, seed=2)
    state = random_state(model, batch, seed=3)

    logits, _, aux = model(tokens, state, return_aux=True)
    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB), tokens_of(batch * time, 1, seed=4).reshape(-1)
    ) + model.config.pred_loss_weight * aux["pred_loss"]
    loss.backward()

    params = dict(model.named_parameters())

    def check(name: str) -> None:
        grad = params[name].grad
        assert grad is not None, f"{name}: no gradient"
        assert torch.isfinite(grad).all(), f"{name}: non-finite gradient"
        assert grad.abs().sum() > 0, f"{name}: zero gradient"

    for name in ("embedding.weight", "encoder.weight", "decoder_x.weight", "decoder_y.weight",
                 "predictor.weight", "lm_head.weight"):
        check(name)
    for l, block in enumerate(model.blocks):
        for name in ("decay_logits", "timescale_logits", "gamma_logit"):
            check(f"blocks.{l}.{name}")
        # The surprise threshold is a fixed buffer in v0.1.
        assert not block.tau.requires_grad
        assert block.tau.grad is None
    assert not any(name.endswith("tau") for name in params)


# Test 3 -------------------------------------------------------------------


def test_causality():
    model = make_model()
    batch, time = 2, 7
    tokens = tokens_of(batch, time, seed=5)
    state = random_state(model, batch, seed=6)
    t0 = 3

    logits_a, _, _ = model(tokens, state)
    logits_b, _, _ = model(perturb(tokens, t0), state)

    assert torch.equal(logits_a[:, :t0], logits_b[:, :t0])
    assert not torch.equal(logits_a[:, t0:], logits_b[:, t0:])


# Test 4 -------------------------------------------------------------------


def test_predictive_read_is_past_only():
    model = make_model()
    batch, time = 2, 6
    tokens = tokens_of(batch, time, seed=7)
    state = random_state(model, batch, seed=8)
    t0 = 3

    _, _, aux_a = model(tokens, state, return_trace=True)
    _, _, aux_b = model(perturb(tokens, t0), state, return_trace=True)
    _, _, aux_c = model(perturb(tokens, t0 - 1), state, return_trace=True)
    trace_a, trace_b, trace_c = aux_a["trace"], aux_b["trace"], aux_c["trace"]

    # Traces are [time, layers, batch, ...].
    assert torch.equal(trace_a["a_pred"][t0], trace_b["a_pred"][t0])
    assert torch.equal(trace_a["x_hat"][t0], trace_b["x_hat"][t0])
    # The read is real: nonzero, and it does depend on the previous token.
    assert trace_a["a_pred"][t0].abs().sum() > 0
    assert not torch.equal(trace_a["a_pred"][t0], trace_c["a_pred"][t0])
    # The error and gate do see the current token.
    assert not torch.equal(trace_a["e"][t0], trace_b["e"][t0])
    assert not torch.equal(trace_a["gate"][t0], trace_b["gate"][t0])


# Test 5 -------------------------------------------------------------------


def test_state_persistence():
    model = make_model()
    batch, time = 2, 5
    tokens = tokens_of(batch, time, seed=9)

    logits_zero, state_zero, _ = model(tokens, model.init_state(batch))
    logits_mem, state_mem, _ = model(tokens, random_state(model, batch, seed=10, activity=False))
    logits_both, state_both, _ = model(tokens, random_state(model, batch, seed=11))

    # Both tensors matter. Activity alone does not: the predictive read is
    # norm(memory @ h_prev), which is zero for any h_prev when memory is zero.
    assert not torch.equal(logits_zero, logits_mem)
    assert not torch.equal(logits_zero, logits_both)
    assert not torch.equal(logits_mem, logits_both)
    assert not torch.equal(state_zero.memory, state_mem.memory)
    assert not torch.equal(state_zero.memory, state_both.memory)
    assert not torch.equal(state_mem.activity, state_both.activity)


# Test 6 -------------------------------------------------------------------


def test_state_decay():
    # tau = 1e9 closes the gate exactly: no write, so memory only decays.
    model = make_model(timescales=2, decay_init=(0.7, 0.97), tau=1e9)
    batch, time = 2, 3
    tokens = tokens_of(batch, time, seed=12)
    state = random_state(model, batch, seed=13)

    _, new_state, aux = model(tokens, state, return_aux=True)

    assert aux["write_rate"] == 0.0
    for l, block in enumerate(model.blocks):
        decay = torch.sigmoid(block.decay_logits).detach()
        assert decay[0] < decay[1]  # the fast timescale forgets faster
        for k in range(model.config.timescales):
            expected = decay[k] ** time * state.memory[l, k]
            assert torch.allclose(new_state.memory[l, k], expected, atol=1e-5)
        retained = new_state.memory[l].norm(dim=(-2, -1))  # [timescales, batch]
        assert (retained[0] < retained[1]).all()


# Test 7 -------------------------------------------------------------------


def test_sparsity():
    model = make_model()
    batch, time = 2, 8
    tokens = tokens_of(batch, time, seed=14)
    state = random_state(model, batch, seed=15)

    _, _, aux = model(tokens, state, return_aux=True)
    assert 0.0 <= aux["write_rate"] <= 1.0
    assert 0.0 <= aux["y_nonzero"] <= 1.0
    assert 0.0 <= aux["mean_gate"] <= 1.0

    trace = model(tokens, state, return_trace=True)[2]["trace"]
    gate, y = trace["gate"], trace["y"]
    assert gate.min() >= 0.0 and gate.max() <= 1.0
    assert (y >= 0).all()  # routed activity stays positive
    # The gate is sparse in the exact sense: predictable neurons get zero.
    assert (gate == 0).any()
    assert (gate > 0).any()

    # A threshold above every error closes the gate everywhere.
    closed = make_model(tau=1e9)
    _, _, aux_closed = closed(tokens, state, return_aux=True)
    gate_closed = closed(tokens, state, return_trace=True)[2]["trace"]["gate"]
    assert (gate_closed == 0).all()
    assert aux_closed["write_rate"] == 0.0

    # Positive normalization keeps the support: zeros stay zero.
    x = torch.tensor([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0]])
    normed = positive_l2_normalize(x)
    assert torch.allclose(normed, torch.tensor([[0.0, 0.6, 0.8], [0.0, 0.0, 0.0]]))


# Test 8 -------------------------------------------------------------------


def test_no_nans():
    batch, time = 2, 16
    variants = [("surprise", True), ("coactivation", False), ("coactivation", True)]
    for write_mode, use_prediction in variants:
        model = make_model(write_mode=write_mode, use_prediction=use_prediction)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        state = model.init_state(batch)
        for step in range(4):
            tokens = tokens_of(batch, time, seed=100 + step)
            targets = tokens_of(batch * time, 1, seed=200 + step).reshape(-1)
            logits, state, aux = model(tokens, state, return_aux=True)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets)
            loss = loss + model.config.pred_loss_weight * aux["pred_loss"]
            assert torch.isfinite(loss), f"{write_mode}: non-finite loss at step {step}"
            assert torch.isfinite(logits).all()
            assert torch.isfinite(state.memory).all()
            assert torch.isfinite(state.activity).all()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = detach_state(state)


# Test 9 -------------------------------------------------------------------


def test_state_detachment():
    model = make_model()
    batch, time = 2, 4
    tokens = tokens_of(batch, time, seed=16)
    cfg = model.config
    raw = PHSNState(
        memory=torch.randn(cfg.layers, cfg.timescales, batch, cfg.n, cfg.d, requires_grad=True),
        activity=torch.randn(cfg.layers, batch, cfg.n, requires_grad=True),
    )

    # Without detaching, the state is part of the graph. The activity state
    # reaches the loss only through the predictive read, so the prediction
    # loss has to be part of the backward.
    logits, _, aux = model(tokens, raw, return_aux=True)
    (logits.sum() + aux["pred_loss"]).backward()
    assert raw.memory.grad is not None and raw.activity.grad is not None

    detached = detach_state(raw)
    assert detached is not raw
    assert detached.memory is not raw.memory and detached.activity is not raw.activity
    assert not detached.memory.requires_grad and not detached.activity.requires_grad
    assert detached.memory.grad_fn is None and detached.activity.grad_fn is None

    raw.memory.grad = None
    raw.activity.grad = None
    logits, _, aux = model(tokens, detached, return_aux=True)
    (logits.sum() + aux["pred_loss"]).backward()
    assert raw.memory.grad is None and raw.activity.grad is None


# Test 10 ------------------------------------------------------------------


def test_generation():
    model = make_model()
    prompt = tokens_of(1, 5, seed=17)
    seen: list[int] = []

    def record(_module, args):
        seen.append(args[0].shape[1])

    handle = model.register_forward_pre_hook(record)
    torch.manual_seed(18)
    out, state = generate(model, prompt, 6)
    handle.remove()

    assert out.shape == (1, 5 + 6)
    assert torch.equal(out[:, :5], prompt)
    assert ((out >= 0) & (out < VOCAB)).all()
    # Prompt prefix consumed once, then one token per step: no recomputation.
    assert seen == [4, 1, 1, 1, 1, 1, 1]
    assert isinstance(state, PHSNState)
    assert state.memory.abs().sum() > 0 and state.activity.abs().sum() > 0

    # Streaming with carried state equals one forward over the same sequence.
    seq = tokens_of(1, 7, seed=19)
    logits_full, state_full, _ = model(seq, model.init_state(1))
    step_logits, state_step = [], model.init_state(1)
    for t in range(seq.shape[1]):
        logits_t, state_step, _ = model(seq[:, t : t + 1], state_step)
        step_logits.append(logits_t)
    assert torch.allclose(logits_full, torch.cat(step_logits, dim=1), atol=1e-5)
    assert torch.allclose(state_full.memory, state_step.memory, atol=1e-5)
    assert torch.allclose(state_full.activity, state_step.activity, atol=1e-5)


# State handling across calls -------------------------------------------------


def test_chunk_equals_token_by_token():
    """One forward over a chunk == the same tokens fed one at a time."""
    model = make_model(timescales=2, decay_init=(0.7, 0.97))
    batch, time = 2, 7
    tokens = tokens_of(batch, time, seed=22)
    state = random_state(model, batch, seed=23)
    snapshot = (state.memory.clone(), state.activity.clone())

    logits_chunk, state_chunk, _ = model(tokens, state)

    step_state = state
    step_logits = []
    for t in range(time):
        logits_t, step_state, _ = model(tokens[:, t : t + 1], step_state)
        step_logits.append(logits_t)

    assert torch.allclose(logits_chunk, torch.cat(step_logits, dim=1), atol=1e-5)
    assert torch.allclose(state_chunk.memory, step_state.memory, atol=1e-5)
    assert torch.allclose(state_chunk.activity, step_state.activity, atol=1e-5)
    # Feeding the chunk in pieces did not touch the caller's state either.
    assert torch.equal(state.memory, snapshot[0])
    assert torch.equal(state.activity, snapshot[1])


def test_consecutive_chunks_equal_concatenated():
    """Two chunks with the state carried == one pass over the concatenation."""
    model = make_model(timescales=2, decay_init=(0.7, 0.97))
    batch, time = 2, 10
    tokens = tokens_of(batch, time, seed=24)
    state = random_state(model, batch, seed=25)

    whole_logits, whole_state, _ = model(tokens, state)

    for split in (1, 4, 9):
        first_logits, mid_state, _ = model(tokens[:, :split], state)
        # Detach exactly as the training loop does: values carry, graph does not.
        second_logits, end_state, _ = model(tokens[:, split:], detach_state(mid_state))

        assert torch.allclose(
            whole_logits, torch.cat([first_logits, second_logits], dim=1), atol=1e-5
        ), f"split {split}: logits differ"
        assert torch.allclose(whole_state.memory, end_state.memory, atol=1e-5)
        assert torch.allclose(whole_state.activity, end_state.activity, atol=1e-5)


def test_memory_init():
    model = make_model(timescales=2, decay_init=(0.7, 0.97), memory_init_norm=0.5)
    cfg = model.config
    batch = 3

    zero = model.init_state(batch, memory_init="zero")
    assert (zero.memory == 0).all() and (zero.activity == 0).all()

    rand = model.init_state(
        batch, memory_init="random", generator=torch.Generator().manual_seed(30)
    )
    assert (rand.activity == 0).all()  # activity is never seeded
    slice_norms = rand.memory.norm(dim=(-2, -1))
    assert slice_norms.shape == (cfg.layers, cfg.timescales, batch)
    # Fixed norm per [n, d] slice, not a fixed standard deviation per entry.
    assert torch.allclose(slice_norms, torch.full_like(slice_norms, 0.5), atol=1e-5)
    # Independent draws, reproducible from the generator.
    assert not torch.equal(rand.memory[0, 0, 0], rand.memory[0, 0, 1])
    again = model.init_state(
        batch, memory_init="random", generator=torch.Generator().manual_seed(30)
    )
    assert torch.equal(rand.memory, again.memory)

    # The config default is the spec's zero start; the training script opts in.
    assert PHSNConfig(vocab_size=VOCAB).memory_init == "zero"
    assert (make_model().init_state(1).memory == 0).all()
    assert (make_model(memory_init="random").init_state(1).memory != 0).any()


def test_coactivation_zero_start_is_degenerate():
    """Diagnostic, kept on purpose: from zero memory the coactivation write is a
    fixed point with no gradient, so the original PHSN-0 start can only learn a
    context-free model."""
    model = make_model(write_mode="coactivation", use_prediction=False)
    batch, time = 2, 6
    tokens = tokens_of(batch, time, seed=31)

    logits, state, aux = model(tokens, model.init_state(batch), return_aux=True)
    assert (state.memory == 0).all()
    assert aux["memory_norm"] == 0.0
    assert aux["y_nonzero"] == 0.0
    # With a dead memory the model is exactly lm_head(x_tokens): no context.
    unigram = model.lm_head(positive_l2_normalize(F.relu(model.embedding(tokens))))
    assert torch.allclose(logits, unigram, atol=1e-5)

    # Training does not break the symmetry: nothing that feeds the write moves.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    params = dict(model.named_parameters())
    for _ in range(3):
        logits, state, _ = model(tokens, model.init_state(batch))
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name in ("encoder.weight", "decoder_y.weight", "decoder_y.bias", "decoder_x.bias"):
            grad = params[name].grad
            assert grad is None or grad.abs().sum() == 0, f"{name} received a gradient"
        optimizer.step()
        assert (state.memory == 0).all()

    # Same weights from a fixed-norm random start: it does write.
    started = make_model(write_mode="coactivation", use_prediction=False)
    start = started.init_state(
        batch, memory_init="random", generator=torch.Generator().manual_seed(32)
    )
    _, state, aux = started(tokens, start, return_aux=True)
    assert state.memory.abs().sum() > 0
    assert aux["y_nonzero"] > 0
    assert aux["write_energy"] > 0


def test_aux_metrics():
    """Metric definitions, recomputed from the trace for a one-layer model."""
    model = make_model(layers=1)
    cfg = model.config
    batch, time = 2, 6
    tokens = tokens_of(batch, time, seed=33)
    state = random_state(model, batch, seed=34)

    _, new_state, aux = model(tokens, state, return_aux=True)
    trace = model(tokens, state, return_trace=True)[2]["trace"]

    # Traces are [time, layers, batch, ...]; layer 0 sees x_tokens directly.
    x_in = positive_l2_normalize(F.relu(model.embedding(tokens)), cfg.eps).transpose(0, 1)
    gate, e = trace["gate"][:, 0], trace["e"][:, 0]
    key = gate * x_in
    value = model.blocks[0].message_norm(model.encoder(e))

    assert torch.allclose(aux["write_rate"], (gate > 0).to(gate.dtype).mean(), atol=1e-6)
    assert torch.allclose(aux["mean_gate"], gate.mean(), atol=1e-6)
    assert torch.allclose(aux["pred_error"], e.abs().mean(), atol=1e-6)
    # Per token and layer: |e| summed over the active coordinates of that step
    # (batch pooled) divided by their count, then averaged over steps.
    active = (x_in > 0).sum(dim=(-2, -1)).clamp_min(1)
    per_step = (e.abs().sum(dim=(-2, -1)) / active).mean()
    assert torch.allclose(aux["pred_error_active"], per_step, atol=1e-6)
    # It is a real restriction: x_hat is nonzero on coordinates x_in never
    # activated, so the active-only error is not the same number as pred_error.
    assert ((e != 0) & ~(x_in > 0)).any()
    assert torch.allclose(aux["write_mass"], key.sum(dim=-1).mean(), atol=1e-5)
    energy = (key.square().sum(dim=-1) * value.square().sum(dim=-1)).mean()
    assert torch.allclose(aux["write_energy"], energy, atol=1e-5)

    assert aux["layer_memory_norms"].shape == (cfg.layers,)
    expected = new_state.memory.norm(dim=(-2, -1)).mean(dim=(1, 2))
    assert torch.allclose(aux["layer_memory_norms"], expected, atol=1e-6)
    assert torch.allclose(aux["memory_norm"], expected.mean(), atol=1e-6)


# Config validation (section 4) ---------------------------------------------


def test_config_validation():
    PHSNConfig(vocab_size=VOCAB, write_mode="coactivation", use_prediction=False)
    bad = [
        dict(n=0),
        dict(d=0),
        dict(layers=0),
        dict(timescales=0),
        dict(timescales=2),  # len(decay_init) != timescales
        dict(decay_init=(1.0,)),  # decay must be strictly inside (0, 1)
        dict(tau=-0.1),
        dict(write_mode="hebbian"),
        dict(write_mode="surprise", use_prediction=False),
        dict(memory_init="noise"),
        dict(memory_init_norm=0.0),
    ]
    for kwargs in bad:
        try:
            PHSNConfig(vocab_size=VOCAB, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"config should be rejected: {kwargs}")


if __name__ == "__main__":
    failed = 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    print("all tests passed" if not failed else f"{failed} test(s) failed")
    raise SystemExit(1 if failed else 0)
