"""PHSN v0.1 — Predictive Hebbian State Network.

Small trainable research prototype: a sparse, positive neuron space with a
low-rank Hebbian synaptic state that is written with prediction error
("surprise") instead of raw co-activation.

Everything is dense PyTorch; no sparse kernels, no top-k, no positional
encoding. See train_phsn.py for the training loop and test_phsn.py for the
mechanism tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PHSNConfig:
    vocab_size: int

    # Neuron and low-rank dimensions
    n: int = 2048
    d: int = 64
    layers: int = 4

    # Number of synaptic timescales per layer
    timescales: int = 1

    # Must have length equal to timescales
    decay_init: tuple[float, ...] = (0.7,)

    # Fixed surprise threshold for v0.1
    tau: float = 0.01

    # Initial surprise-routing strength
    gamma_init: float = 0.1

    # Auxiliary prediction-loss weight
    pred_loss_weight: float = 0.05

    dropout: float = 0.0

    tie_embeddings: bool = True
    tie_predictor: bool = False

    # "coactivation" or "surprise"
    write_mode: str = "surprise"

    # Enables predictive read and prediction loss
    use_prediction: bool = True

    # Start state: "zero" is the spec's initialization. "random" gives every
    # [n, d] memory slice the Frobenius norm memory_init_norm. The coactivation
    # write cannot leave zero memory (see PHSN.init_state), so "zero" is a
    # degenerate start for write_mode="coactivation".
    memory_init: str = "zero"
    memory_init_norm: float = 1.0

    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError(f"n must be > 0, got {self.n}")
        if self.d <= 0:
            raise ValueError(f"d must be > 0, got {self.d}")
        if self.layers <= 0:
            raise ValueError(f"layers must be > 0, got {self.layers}")
        if self.timescales <= 0:
            raise ValueError(f"timescales must be > 0, got {self.timescales}")
        if len(self.decay_init) != self.timescales:
            raise ValueError(
                "len(decay_init) must equal timescales, got "
                f"{len(self.decay_init)} != {self.timescales}"
            )
        for decay in self.decay_init:
            if not 0.0 < decay < 1.0:
                raise ValueError(f"each decay must satisfy 0 < decay < 1, got {decay}")
        if self.tau < 0:
            raise ValueError(f"tau must be >= 0, got {self.tau}")
        if self.write_mode not in ("coactivation", "surprise"):
            raise ValueError(
                f"write_mode must be 'coactivation' or 'surprise', got {self.write_mode!r}"
            )
        if self.write_mode == "surprise" and not self.use_prediction:
            raise ValueError("write_mode='surprise' requires use_prediction=True")
        if self.memory_init not in ("zero", "random"):
            raise ValueError(f"memory_init must be 'zero' or 'random', got {self.memory_init!r}")
        if self.memory_init_norm <= 0:
            raise ValueError(f"memory_init_norm must be > 0, got {self.memory_init_norm}")


@dataclass
class PHSNState:
    # [layers, timescales, batch, n, d]
    memory: torch.Tensor

    # [layers, batch, n]
    activity: torch.Tensor


def positive_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize along the last dim without shifting the support.

    No mean subtraction: the vector stays non-negative, so zeros stay zeros.
    """
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def detach_state(state: PHSNState) -> PHSNState:
    """Cut the recurrent state off the autograd graph (truncated BPTT)."""
    return PHSNState(
        memory=state.memory.detach(),
        activity=state.activity.detach(),
    )


def _inv_softplus(value: float) -> float:
    # softplus(log(expm1(v))) == v. The floor only keeps gamma_init=0 from
    # producing a -inf parameter; softplus of it is ~1e-6.
    return math.log(math.expm1(max(value, 1e-6)))


class PHSNBlock(nn.Module):
    """Per-layer state parameters. The low-rank graph parameters are shared
    and live on PHSN."""

    def __init__(self, config: PHSNConfig) -> None:
        super().__init__()
        self.decay_logits = nn.Parameter(
            torch.logit(torch.tensor(config.decay_init, dtype=torch.float32))
        )
        self.timescale_logits = nn.Parameter(torch.zeros(config.timescales))
        self.gamma_logit = nn.Parameter(torch.tensor(_inv_softplus(config.gamma_init)))
        self.message_norm = nn.LayerNorm(config.d, elementwise_affine=False)
        # Fixed threshold in v0.1: a buffer, never a trainable parameter.
        self.register_buffer("tau", torch.tensor(float(config.tau)))


class PHSN(nn.Module):
    def __init__(self, config: PHSNConfig) -> None:
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.n)

        self.encoder = nn.Linear(config.n, config.d, bias=False)
        self.decoder_x = nn.Linear(config.d, config.n, bias=True)
        self.decoder_y = nn.Linear(config.d, config.n, bias=True)
        self.predictor = nn.Linear(config.d, config.n, bias=True)

        self.lm_head = nn.Linear(config.n, config.vocab_size, bias=False)

        if config.tie_predictor:
            self.predictor.weight = self.decoder_y.weight
            self.predictor.bias = self.decoder_y.bias
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        self.blocks = nn.ModuleList(PHSNBlock(config) for _ in range(config.layers))

        self._init_parameters()

    def _init_parameters(self) -> None:
        cfg = self.config
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.encoder.weight, std=0.02)
        nn.init.normal_(self.decoder_x.weight, std=0.02)
        nn.init.zeros_(self.decoder_x.bias)
        nn.init.normal_(self.decoder_y.weight, std=0.02)
        # Negative bias encourages sparse positive outputs after ReLU.
        nn.init.constant_(self.decoder_y.bias, -0.1)
        if not cfg.tie_predictor:
            nn.init.normal_(self.predictor.weight, std=0.02)
            nn.init.zeros_(self.predictor.bias)
        if not cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        memory_init: str | None = None,
        generator: torch.Generator | None = None,
    ) -> PHSNState:
        """Zero state, or memory drawn at a fixed Frobenius norm per [n, d] slice.

        The coactivation write has a fixed point at zero memory: the contextual
        read is then zero, so y = 0, the value E(y) = 0, and the write is zero,
        with zero gradient on everything that could break the symmetry. A
        coactivation model started from zeros therefore never writes. Activity
        is always zero: it cannot seed anything, since the predictive read is
        norm(memory @ h_prev).
        """
        cfg = self.config
        device = device if device is not None else self.embedding.weight.device
        dtype = dtype if dtype is not None else self.embedding.weight.dtype
        mode = cfg.memory_init if memory_init is None else memory_init
        shape = (cfg.layers, cfg.timescales, batch_size, cfg.n, cfg.d)

        if mode == "zero":
            memory = torch.zeros(shape, device=device, dtype=dtype)
        elif mode == "random":
            memory = torch.randn(shape, device=device, dtype=dtype, generator=generator)
            # Scale each slice, not each entry: the norm is what the read sees.
            scale = cfg.memory_init_norm / memory.norm(dim=(-2, -1), keepdim=True).clamp_min(cfg.eps)
            memory = memory * scale
        else:
            raise ValueError(f"memory_init must be 'zero' or 'random', got {mode!r}")

        return PHSNState(
            memory=memory,
            activity=torch.zeros(cfg.layers, batch_size, cfg.n, device=device, dtype=dtype),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        state: PHSNState | None = None,
        return_aux: bool = False,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, PHSNState, dict | None]:
        """tokens: [batch, time] -> (logits [batch, time, vocab], new state, aux|None).

        The input state is read before it is updated and is never mutated.
        """
        cfg = self.config
        batch, time = tokens.shape
        if state is None:
            state = self.init_state(batch, tokens.device)

        # Running state. Every token reads it before writing it, so within one
        # call the memory and activity carry across tokens. The caller's
        # tensors are only rebound, never mutated.
        layer_memory = list(state.memory.unbind(0))  # per layer: [timescales, batch, n, d]
        layer_activity = list(state.activity.unbind(0))  # per layer: [batch, n]

        x_tokens = positive_l2_normalize(F.relu(self.embedding(tokens)), cfg.eps)

        surprise = cfg.write_mode == "surprise"
        predict = cfg.use_prediction

        logits_list: list[torch.Tensor] = []
        # Per token: {name: [layers, ...]}.
        trace_steps: list[dict[str, list[torch.Tensor]]] = []
        trace_names = ("a_pred", "a_ctx", "x_hat", "e", "gate", "y")

        pred_loss_sum = x_tokens.new_zeros(())
        pred_error_sum = x_tokens.new_zeros(())
        write_rate_sum = x_tokens.new_zeros(())
        mean_gate_sum = x_tokens.new_zeros(())
        y_nonzero_sum = x_tokens.new_zeros(())
        write_mass_sum = x_tokens.new_zeros(())
        write_energy_sum = x_tokens.new_zeros(())
        active_error_sum = x_tokens.new_zeros(())
        count = 0

        for t in range(time):
            x = x_tokens[:, t]
            step_trace: dict[str, list[torch.Tensor]] = {name: [] for name in trace_names}

            for l, block in enumerate(self.blocks):
                x_in = x
                h_prev = layer_activity[l]  # this layer's input at the previous token
                memory_k = layer_memory[l]  # this layer's memory before this token

                # 2a. Combine the timescales: memory_k is [timescales, batch, n, d].
                beta = torch.softmax(block.timescale_logits, dim=0)
                memory_read = torch.einsum("k,kbnd->bnd", beta, memory_k)

                # 2b. Contextual read: current activity queries memory.
                a_ctx = block.message_norm(torch.einsum("bnd,bn->bd", memory_read, x_in))

                # 2c. Predictive read: previous token's activity queries memory.
                # Past-only: never touches x_in.
                if predict:
                    a_pred = block.message_norm(torch.einsum("bnd,bn->bd", memory_read, h_prev))

                    # 2d. Predict the current activation; error is detached.
                    x_hat = F.relu(self.predictor(a_pred))
                    e = (x_in - x_hat.detach()).detach()
                    pred_loss_sum = pred_loss_sum + F.smooth_l1_loss(x_hat, x_in.detach())

                    # 2e. Sparse surprise gate.
                    gate = F.relu(e.abs() - block.tau)
                    gate = gate / (1.0 + gate)

                # 2f. Route the current activity.
                if surprise:
                    gamma = F.softplus(block.gamma_logit)
                    y = (F.relu(self.decoder_y(a_ctx)) + gamma * F.relu(e)) * x_in
                else:
                    y = F.relu(self.decoder_y(a_ctx)) * x_in

                # 2g. Select the memory value.
                if surprise:
                    key = gate * x_in
                    value = block.message_norm(self.encoder(e))
                else:
                    key = x_in
                    value = block.message_norm(self.encoder(y))

                # 2h. Rank-one Hebbian update of every timescale.
                decay = torch.sigmoid(block.decay_logits)
                new_layer_memory = (
                    decay[:, None, None, None] * memory_k
                    + (key.unsqueeze(-1) * value.unsqueeze(-2)).unsqueeze(0)
                )

                # 2i. Next layer's input.
                x_next = positive_l2_normalize(
                    x_in + F.relu(self.decoder_x(self.encoder(y))), cfg.eps
                )

                # 2j. The layer's activity is its input, not its output.
                layer_memory[l] = new_layer_memory
                layer_activity[l] = x_in

                if return_trace:
                    step_trace["a_ctx"].append(a_ctx)
                    step_trace["y"].append(y)
                    if predict:
                        step_trace["a_pred"].append(a_pred)
                        step_trace["x_hat"].append(x_hat)
                        step_trace["e"].append(e)
                        step_trace["gate"].append(gate)

                if return_aux:
                    y_nonzero_sum = y_nonzero_sum + (y > 0).to(y.dtype).mean()
                    write_mass_sum = write_mass_sum + key.sum(dim=-1).mean()
                    write_energy_sum = write_energy_sum + (
                        key.square().sum(dim=-1) * value.square().sum(dim=-1)
                    ).mean()
                    if predict:
                        pred_error_sum = pred_error_sum + e.abs().mean()
                        mean_gate_sum = mean_gate_sum + gate.mean()
                        # |e| over the active coordinates (x_in > 0) only,
                        # averaged per token and layer so that each one counts
                        # equally however sparse its support is.
                        active = x_in > 0
                        active_error_sum = active_error_sum + (
                            e.abs().sum() / active.sum().clamp_min(1)
                        )
                    if surprise:
                        write_rate_sum = write_rate_sum + (gate > 0).to(gate.dtype).mean()
                    else:
                        # Nothing is gated in coactivation mode: report the
                        # support that was actually written (key = x_in).
                        write_rate_sum = write_rate_sum + (key > 0).to(key.dtype).mean()
                    count += 1

                x = x_next

            logits_list.append(self.lm_head(x))
            if return_trace:
                trace_steps.append(step_trace)

        logits = torch.stack(logits_list, dim=1)
        new_state = PHSNState(
            memory=torch.stack(layer_memory, dim=0),
            activity=torch.stack(layer_activity, dim=0),
        )

        aux: dict | None = None
        if return_aux or return_trace:
            aux = {}
        if return_aux:
            denom = max(count, 1)
            # write_mass:         mean L1 norm of the key (synaptic weight added)
            # write_energy:       mean ‖key ⊗ value‖_F² = ‖key‖₂²·‖value‖₂²
            # pred_error_active:  mean |e| over coordinates with x_in > 0
            # layer_memory_norms: per-layer mean Frobenius norm, shape [layers]
            aux.update(
                {
                    "pred_loss": pred_loss_sum / denom,
                    "pred_error": pred_error_sum / denom,
                    "pred_error_active": active_error_sum / denom,
                    "write_rate": write_rate_sum / denom,
                    "write_mass": write_mass_sum / denom,
                    "write_energy": write_energy_sum / denom,
                    "mean_gate": mean_gate_sum / denom,
                    "y_nonzero": y_nonzero_sum / denom,
                    "memory_norm": new_state.memory.norm(dim=(-2, -1)).mean(),
                    "layer_memory_norms": new_state.memory.norm(dim=(-2, -1)).mean(dim=(1, 2)),
                }
            )
        if return_trace:
            # Each trace: [time, layers, ...].
            aux["trace"] = {
                name: torch.stack([torch.stack(step[name], dim=0) for step in trace_steps], dim=0)
                for name in trace_names
                if trace_steps and trace_steps[0][name]
            }

        return logits, new_state, aux
