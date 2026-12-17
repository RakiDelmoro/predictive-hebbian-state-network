# Predictive Hebbian State Network (PHSN v0.1)

Research prototype testing one hypothesis: **at a fixed parameter and state budget, does
writing only prediction errors — rather than all co-activations — into a sparse,
multi-timescale synaptic state improve memory efficiency and long-context modeling?**

Small, trainable PyTorch prototype. Dense operations only: no sparse kernels, no top-k,
no RoPE/ALiBi, no consolidation, no biological simulation. Three files, no package.

## Status

| Question | Status |
|---|---|
| Implementation correct (causality, past-only read, state carry, gradients, no NaNs) | verified, 22 tests |
| Surprise write is cheaper than coactivation write | measured: ~770× lower write energy at ~equal loss, one seed |
| That saving converts into better memory at a fixed state budget | **not established** |
| Transition addressing makes key→value recall representable | verified at the state level |
| Addresses from ReLU activities are distinguishable | **no** without centering: 0.317 mean off-diagonal cosine |
| Transition memory solves associative recall | **no** — centered addresses stay at chance: carried 0.039–0.086 vs zerostate 0.039–0.109 over 12 grid runs; see Recall below |

The tests establish implementation correctness. The runs establish that every variant
learns. Neither establishes that surprise-gated plasticity is better than coactivation
plasticity. `write_energy` is a measure of state movement per token — **not** FLOPs,
wall-clock time, or kernel speed. The implementation still performs dense operations.

## Layout

```
phsn.py         PHSNConfig, PHSNState, PHSNBlock, PHSN, positive_l2_normalize, detach_state
train_phsn.py   char corpus, sequential stream, training loops, variants, generation
test_phsn.py    unit tests
runs/           committed logs and per-step metrics of reported experiments
```

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
```

## Run

```bash
.venv/bin/python test_phsn.py                                    # 22 tests
.venv/bin/python train_phsn.py --variant phsn1 --steps 500       # char corpus
.venv/bin/python train_phsn.py --variant phsn0 --reset-state     # experiment D control
.venv/bin/python train_phsn.py --task recall --variant phsn1-transition \
    --pairs 8 --seq-len 64 --steps 1000 --batch-size 8
```

`--ckpt-dir` defaults to `./checkpoints`, which is not tracked by git. Training writes
`<task>_<variant>_<state_mode>_seed<seed>.jsonl` (one record per logged step) next to the
checkpoint, and prints the same metrics.

## Model

Per token, per layer, state is read before it is updated:

```
memory_read = Σ_k β_k · memory_k              β = softmax(timescale_logits)
a_ctx  = message_norm(einsum(memory_read, x_in))      current activity queries memory
a_pred = message_norm(einsum(memory_read, h_prev))    previous activity queries memory
x_hat  = relu(predictor(a_pred))                      past-only prediction
e      = (x_in - x_hat.detach()).detach()             signed, detached error
gate   = relu(|e| - τ) / (1 + relu(|e| - τ))
y      = (relu(decoder_y(a_ctx)) + γ·relu(e)) · x_in  surprise mode
memory_k ← decay_k · memory_k + key ⊗ value           rank-one Hebbian write
x_next = positive_l2_normalize(x_in + relu(decoder_x(encoder(y))))
```

`activity` stores `x_in` of the layer, i.e. the *input* of that layer at token `t`, which
is what makes the next token's predictive read past-only. The error, gate, key and value
are detached: the language-model loss cannot manipulate the surprise signal directly; the
predictor learns through the auxiliary prediction loss only.

### Write-key modes

| `write_key` | key | value (surprise) | Meaning |
|---|---|---|---|
| `current` (v0.1) | `gate · x_in` | `encoder(gate·e)` | auto-association: what co-occurs with this symbol |
| `previous` | `h_prev` | `encoder(gate·e)` | transition memory: what follows this context |

In transition mode the gate controls the **content**, never the address: gating the key
would distort the address with the current surprise. With `write_key="previous"` a
key→value binding is representable — a trace written at token `t+1` is addressed by token
`t`'s activity, which is exactly what a later query with that key needs. With
`write_key="current"` it is not: the trace is addressed by the value token itself, so a
query with the key can never reach it. That is why the recall task is used to compare them.

### Address degeneracy

The read is linear in the address: `read = Σ_i (k_i · q) v_i`. Retrieval needs
off-target overlaps far smaller than the target's. Measured on the model's own
activations with `n=2048`, `relu(embedding)` and L2 normalization:

| Code | mean off-diagonal cosine |
|---|---|
| `relu(embedding)`, normalized (spec behaviour) | **0.317** |
| `relu(embedding) − per-vector mean` | 0.030 |
| raw embedding, no ReLU | 0.018 |

`relu(z) = z/2 + |z|/2`, and the `|z|/2` term is nearly the same for every symbol,
so all addresses share a large positive offset that L2 normalization cannot remove.
With 24 traces in the state (4 pairs + 20 filler), one example gives
`cos(read, target) = 0.488` — half the retrieved vector is crosstalk, and the target
is no larger than the sum of the interference. `address_center=True` subtracts the
per-vector mean of the activity at *use* time (the stored activity is unchanged and
stays positive) and lifts the same measurement to ~0.99.

### Positive normalization

`positive_l2_normalize` divides by the L2 norm without subtracting a mean, so ReLU
support is preserved. LayerNorm is used only on the `d`-dimensional message, never on the
`n`-dimensional neuron vector.

## Variants

All variants are configuration flags on one class.

| Variant | Prediction | Write mode | Key | Timescales | Decays |
|---|---|---|---|---|---|
| `phsn0-current` | off | coactivation | current | 1 | 0.7 |
| `phsn0-zero-current` | off | coactivation | current | 1 | 0.7, **zero start** (diagnostic) |
| `phsn1-current` | on | surprise | current | 1 | 0.7 |
| `phsn1t-current` | on, tied predictor | surprise | current | 1 | 0.7 |
| `phsn1-coact-current` | on | coactivation | current | 1 | 0.7 |
| `phsn2-current` | on | surprise | current | 2 | 0.7, 0.97 |
| `phsn0-transition` | off | coactivation | previous | 1 | 0.7 |
| `phsn1-transition` | on | surprise | previous | 1 | 0.7 |
| `phsn1-coact-transition` | on | coactivation | previous | 1 | 0.7 |
| `phsn1-transition-slow` | on | surprise | previous | 1 | 0.97 |
| `phsn2-transition` | on | surprise | previous | 2 | 0.7, 0.97 |
| `phsn0-transition-c` | off | coactivation | previous, centered | 1 | 0.97 |
| `phsn1-coact-transition-c` | on | coactivation | previous, centered | 1 | 0.97 |
| `phsn1-transition-c` | on | surprise | previous, centered | 1 | 0.97 |
| `phsn1-transition-c-fast` | on | surprise | previous, centered | 1 | 0.7 |

Legacy names `phsn0`, `phsn1`, `phsn1t`, `phsn1-coact`, `phsn2`, `phsn0-zero` are aliases
of the `-current` variants, kept so the committed baseline runs reproduce with their
original commands.

Parameters that a variant cannot use do not exist: `predictor` is not constructed when
`use_prediction=False`; `gamma_logit` exists only in surprise mode; `timescale_logits`
only when `timescales > 1` (a softmax over one logit has exactly zero gradient). A test
asserts every trainable parameter of every variant receives a nonzero finite gradient.
Parameter counts at `n=2048, d=64, layers=4, vocab=65`: phsn0 468,996; phsn1t 469,000;
phsn1 602,120; phsn1-coact 602,116; phsn2 602,132; transition variants identical to their
current-key counterparts.

## State handling

- `forward` returns a **new** `PHSNState`; the input state is never mutated.
- Training detaches the state between truncated-BPTT chunks (`detach_state`). The model
  itself never detaches, so a chunk fed in one call observes carried graph.
- On corpus wrap, the rows that restarted are reset to their **initial** state
  (`reset_rows`), not to zero, so nonzero initialization survives a wrap.
- `init_state(batch, memory_init="random", memory_init_norm=1.0)` draws each layer's
  `[n, d]` slice i.i.d. normal and rescales it to that Frobenius norm. Activity starts at
  zero. `memory_init="zero"` is the spec's original initialization.

**The zero start is a fixed point of the coactivation write.** With zero memory,
`a_ctx = LayerNorm(0) = 0`, so `y = relu(decoder_y(0))·x_in = 0`, so the value is
`LayerNorm(encoder(0)) = 0` and the write is zero — and the gradient into `encoder`,
`decoder_y` and `decoder_x` is zero too, so training cannot leave it. `phsn0-zero-current`
is kept only as a documented diagnostic; the primary baseline uses random memory.

## Recall task

Generated online, fresh every step (`RecallTask`):

```
k1 v1  k2 v2  ...  kP vP   sep   filler ... filler   qmark   qkey   ?=value(qkey)
└────────── P=8 pairs, distinct keys ─────────┘
```

16 key ids, 16 value ids, `P ∈ {4, 8}`, `seq_len ∈ {12, 20, 64}`, key order and mapping
random per example, answer only at the final position and never at the query position.
Chance is `1/num_values`. Loss is cross-entropy on the answer token only. State resets at
the start of every example; examples are processed in `--chunks` chunks with the state
carried between them, which is what makes state carry a variable:

- `--chunks > 1`, carried: the pairs in earlier chunks remain retrievable.
- `--chunks > 1`, `--reset-state`: the state is re-initialized at each chunk boundary, so
  only pairs inside the last chunk can be recalled. Expected accuracy is
  `J/P + (1 - J/P)/num_values`, where `J` is the number of pairs in the last chunk.
- Chance-level accuracy with carried == reset means the memory path is not connected.

## Metrics

Per logged step (`aux` in the forward, aggregated over batch within a token, then over
tokens and layers):

| Metric | Definition |
|---|---|
| `pred_loss` | Smooth-L1 between `x_hat` and detached `x_in` |
| `write_mass` | mean L1 norm of the key |
| `write_energy` | mean ‖key ⊗ value‖²_F = ‖key‖₂²·‖value‖₂² |
| `layer_write_energy` | the same, per layer and per timescale |
| `write_rate` | fraction of gated coordinates with `gate > 0`; in coactivation mode, the support of the written key |
| `mean_gate`, `pred_error` | mean gate, mean \|e\| |
| `pred_error_active` | mean \|e\| over coordinates with `x_in > 0` |
| `pred_error_rel` | ‖e‖₂ / ‖x_in‖₂ |
| `base_y_sparsity`, `error_y_sparsity`, `y_nonzero`, `x_nonzero` | support fractions of the three routing terms and the activation |
| `memory_norm`, `layer_memory_norms`, `timescale_memory_norms` | state norms, overall, per layer, per layer-and-timescale |
| `a_ctx_norm`, `a_pred_norm` | raw read norms before `message_norm` |
| `gradient_norm_pre_clip`, `gradient_norm_post_clip` | global gradient norm before and after clipping |

Training logs additionally record `lm_loss`, `total_loss`, `perplexity`, `accuracy`
(recall), `tokens_per_second`, and, for recall, `eval_accuracy_carried` / `_reset` and
`eval_loss_carried` / `_reset`.

## Results

### Character corpus, 500 steps, seed 0, `block_size=128`, state carried

Mean over the last 50 steps. Corpus unigram entropy 2.941 nats; all four are below it.

| Variant | LM loss | Pred loss | Write energy | Memory norm | Grad pre → post clip |
|---|---|---|---|---|---|
| `phsn0-current` | 2.204 | — | 63.19 | 12.25 | 1.573 → 0.991 |
| `phsn1-current` | 2.232 | 0.00026 | 0.082 | 0.44 | 2.112 → 0.999 |
| `phsn1t-current` | 2.426 | 0.05588 | 1.526 | 1.95 | 1.251 → 0.967 |
| `phsn2-current` | 2.398 | 0.00028 | 0.088 | 1.52 | 0.981 → 0.876 |

Reading: the surprise gate costs ~770× less write energy per token at a loss 0.03 nats
worse — a difference one seed cannot resolve, so treat the two as tied. Tying the
predictor to the routing decoder hurts both prediction and LM loss. Two timescales did not
help on this corpus, which has no long-range structure to store.

### Recall

| Run | Config | Carried | Reset | Note |
|---|---|---|---|---|
| fixed mapping | 4 pairs, 64 tok, decay 0.7 | 1.000 | 1.000 | learned in the weights, not the state: one mapping makes the answer a function of the query key alone |
| random mapping | 8 pairs, 64 tok, decay 0.7 | 0.086 | 0.086 | at chance; `0.7^44 = 1.6e-7`, the pair trace is gone before the query |
| random mapping | 4 pairs, 12 tok, decay 0.7 | 0.133 | 0.062 | state first shows an effect after step 450 of 500; 500 steps is too few |
| random mapping, 0.97 | 8 pairs, 64 tok | 0.070 | 0.070 | 1000 steps; horizon was reachable and the state was still ignored |
| random filler, 0.97 | 8 pairs, 64 tok | 0.086 | 0.086 | 1500 steps; `carried == reset == zero`, loss 2.786 vs the 2.773 floor |
| random filler, lr 1e-3 | 4 pairs, 32 tok | 0.125 | 0.062 | `carried == zero` exactly; the reset control is out of distribution (see below) |
| centered, surprise (`phsn1-transition-c`) | 4 pairs, 32 tok, pilot | 0.125 | 0.070 | seed 0, 1000 steps; zerostate 0.125 |
| centered, coact (`phsn1-coact-transition-c`) | 4 pairs, 32 tok, pilot | 0.055 | 0.055 | seed 0, 1000 steps; zerostate 0.055 |
| centered, surprise (`phsn1-transition-c`) | 8 pairs, 64 tok, grid | 0.039–0.086 (mean 0.057) | 0.039–0.086 (mean 0.055) | seeds 0–2, 1000 steps; zerostate 0.039–0.086 (mean 0.057) |
| centered, coact (`phsn1-coact-transition-c`) | 8 pairs, 64 tok, grid | 0.039–0.086 (mean 0.057) | 0.039–0.086 (mean 0.057) | seeds 0–2, 1000 steps; zerostate 0.039–0.102 (mean 0.065) |
| centered, coact, no prediction (`phsn0-transition-c`) | 8 pairs, 64 tok, grid | 0.039–0.086 (mean 0.057) | 0.039–0.086 (mean 0.057) | seeds 0–2, 1000 steps; zerostate 0.039–0.109 (mean 0.070) |
| centered, surprise, decay 0.7 (`phsn1-transition-c-fast`) | 8 pairs, 64 tok, grid | 0.039–0.086 (mean 0.055) | 0.039–0.086 (mean 0.055) | seeds 0–2, 1000 steps; zerostate 0.039–0.086 (mean 0.055) |

The first 64-token failure was a horizon limit: with decay 0.7 a trace `t` tokens old is
`0.7^t` relative to the freshest write, which underflows over a 44-token gap. Fixing the
horizon (0.97) and the filler (random ids instead of one repeated constant) did **not**
fix recall, which is what led to the address measurement above.

**The reset control is confounded.** Resetting mid-sequence installs the random initial
memory, a state the model never sees during training, so it degrades every prediction
(loss 4.58 instead of 2.77) rather than removing information. The valid control is
`eval_accuracy_zerostate`: same inputs, no memory at all. When `carried == zerostate`,
the answer does not depend on the state. The proper carried-vs-reset ablation trains two
models, one with `--reset-state`, and compares them.

## Tests

24 tests: shapes, gradient flow (every trainable parameter, every variant), causality,
past-only predictive read, state persistence, state decay ordering, sparsity bounds and
exact zeros, no NaNs, detachment, generation carrying state, chunk-equals-token-by-token,
two-chunks-equals-concatenation, memory initialization, the zero-start degeneracy, aux
metric definitions recomputed from the trace, transition write-key semantics, single-outer-
product retrieval by key, fixed-mapping task layout and determinism, config validation.

## Limitations

- One seed and a 2,890-character corpus for the language-model comparison.
- `write_energy` is state movement, not compute: the gate does not skip dense work.
- The state's width is `n × d × layers × timescales`; changing `d` changes the parameter
  count too, so a `d` sweep is a scaling study, not an isolated state-capacity study.
- No associative-recall result above chance yet.
