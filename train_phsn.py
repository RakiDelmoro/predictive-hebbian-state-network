"""PHSN v0.1 training: character-level corpus, sequential stream, truncated BPTT.

Usage:
    python train_phsn.py --variant phsn1
    python train_phsn.py --variant phsn0 --reset-state
    python train_phsn.py --variant phsn2 --data corpus.txt --steps 500

Variants are configuration flags on PHSNConfig (section 16 of the spec); there
is one model class. Runs start from random memory at a fixed Frobenius norm
(--memory-init random --memory-init-norm 1.0), identically for every variant:
a coactivation write started from zero memory never writes, so zero is only a
diagnostic (--variant phsn0-zero, or --memory-init zero).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from phsn import PHSN, PHSNConfig, PHSNState, detach_state

# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------

# Small built-in corpus so the script runs with no external files. Pass
# --data to train on a real text file.
BUILTIN_CORPUS = """
The river was low that summer, and the stones showed their pale undersides.
Every morning the ferryman walked the same path down to the landing, counted
the boats, and tested the rope with his weight. He had done this for thirty
years and could not remember a week when the water had behaved as the almanac
promised.

A ledger was kept in the dry room behind the office. In it were the heights
of the river, the names of the barges, and the weather, written in a hand that
grew smaller toward the end of each page. When a page was full the ferryman
copied the totals onto the next, and the old page was folded and tied with
twine. Nobody had ever asked to read the ledger, but it was there, and it was
accurate.

Visitors sometimes asked why he did not replace the rope with a chain. A chain
would last longer, he agreed, but it would not tell him when it was tired. A
rope fray was a kind of message, delivered early, and he preferred messages to
silence. The same was true of the engine. It knocked once before it failed,
and a man who listened heard the knock.

In the village there were two schools of thought about memory. One held that
the past is stored whole and retrieved when needed, like a coat from a hook.
The other held that the past is rebuilt each time it is recalled, and that
every rebuilding changes it a little. The ferryman, who had no opinion in
words, kept the ledger, which supported both.

Winter came early that year. The river rose, then froze at the edges, then
rose again over the ice, and the stones disappeared. The ferry was tied up
for the season. The ledger recorded the date, the height, and nothing else,
because nothing else had happened. That, the ferryman thought, was the
truest entry of the year: a line that wrote down only what surprised him.

When spring returned, the first boat carried a surveyor who wanted to measure
the channel. He had instruments, a notebook, and a plan to return in the
autumn. The ferryman showed him the ledger instead. The surveyor read the
first page, then the last, then the middle, and said that the measurements
agreed with his own within a hand's width. He asked how long it had taken to
compile. Thirty years, said the ferryman, and most of that was waiting for
the river to do something worth writing down.

The surveyor thought about this on the way back. A record that stores
everything is expensive and heavy. A record that stores only what was not
predicted is small, and it is exactly the part that is worth keeping. But it
depends on having a good prediction, and a good prediction depends on having
read the record, and so the two grow together, each one making the other
slightly more useful than it was before.

That is the whole of the idea, and it is not new. Every ledger in the world
works the same way. The only question is what counts as a surprise, and how
long a surprise should be remembered.
"""


class CharVocab:
    """Character-level vocabulary: sorted unique characters."""

    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class SequentialStream:
    """Sequential character stream for truncated BPTT.

    Each batch row reads a contiguous segment of the corpus, in order, and
    wraps to the start of its segment when it runs out. A row that wraps has
    its state reset, because nothing carries across the corpus boundary.
    """

    def __init__(self, data: torch.Tensor, batch_size: int, block_size: int) -> None:
        if data.numel() < batch_size * (block_size + 1):
            raise ValueError(
                f"corpus of {data.numel()} chars is too short for "
                f"batch_size={batch_size} block_size={block_size}"
            )
        self.batch_size = batch_size
        self.block_size = block_size
        self.segments = list(data.chunk(batch_size))
        self.positions = [0] * batch_size

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Returns (tokens, targets, wrapped_rows); both are [batch, block]."""
        tokens, targets, wrapped = [], [], []
        for row, segment in enumerate(self.segments):
            pos = self.positions[row]
            if pos + self.block_size + 1 > segment.numel():
                pos = 0
                wrapped.append(row)
            tokens.append(segment[pos : pos + self.block_size])
            targets.append(segment[pos + 1 : pos + 1 + self.block_size])
            self.positions[row] = pos + self.block_size
        return torch.stack(tokens), torch.stack(targets), wrapped


def reset_rows(state: PHSNState, rows: list[int], initial: PHSNState) -> PHSNState:
    """Return the given batch rows (corpus wrap) to their initial state."""
    if not rows:
        return state
    memory = state.memory.clone()
    activity = state.activity.clone()
    memory[:, :, rows] = initial.memory[:, :, rows]
    activity[:, rows] = initial.activity[:, rows]
    return PHSNState(memory=memory, activity=activity)


# --------------------------------------------------------------------------
# Variants (configuration flags only)
# --------------------------------------------------------------------------

VARIANTS: dict[str, dict] = {
    # BDH-like coactivation write, no predictive read.
    "phsn0": dict(
        use_prediction=False,
        write_mode="coactivation",
        timescales=1,
        decay_init=(0.7,),
        tie_predictor=False,
    ),
    # Predictive error write, one timescale.
    "phsn1": dict(
        use_prediction=True,
        write_mode="surprise",
        timescales=1,
        decay_init=(0.7,),
        tie_predictor=False,
    ),
    # Same, predictor tied to decoder_y (parameter-budget comparison).
    "phsn1t": dict(
        use_prediction=True,
        write_mode="surprise",
        timescales=1,
        decay_init=(0.7,),
        tie_predictor=True,
    ),
    # Experiment B control: predictive read on, coactivation write.
    "phsn1-coact": dict(
        use_prediction=True,
        write_mode="coactivation",
        timescales=1,
        decay_init=(0.7,),
        tie_predictor=False,
    ),
    # Two timescales.
    "phsn2": dict(
        use_prediction=True,
        write_mode="surprise",
        timescales=2,
        decay_init=(0.7, 0.97),
        tie_predictor=False,
    ),
    # Diagnostic only: the spec's zero start. A coactivation write can never
    # leave zero memory, so this trains a unigram model with a dead memory.
    # Not an experimental arm; keep it to reproduce the degeneracy.
    "phsn0-zero": dict(
        use_prediction=False,
        write_mode="coactivation",
        timescales=1,
        decay_init=(0.7,),
        tie_predictor=False,
        memory_init="zero",
    ),
}


def build_config(args: argparse.Namespace, vocab_size: int) -> PHSNConfig:
    flags = dict(VARIANTS[args.variant])
    flags.setdefault("memory_init", args.memory_init)
    return PHSNConfig(
        vocab_size=vocab_size,
        n=args.n,
        d=args.d,
        layers=args.layers,
        pred_loss_weight=args.pred_loss_weight,
        memory_init_norm=args.memory_init_norm,
        **flags,
    )


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


@torch.no_grad()
def generate(
    model: PHSN,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int,
    state: PHSNState | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, PHSNState]:
    """Sample continuation one token at a time, carrying both state tensors.

    The prompt prefix is consumed once; afterwards every forward call sees a
    single token. The full prompt is never recomputed.
    """
    was_training = model.training
    model.eval()
    if prompt_tokens.shape[1] > 1:
        _, state, _ = model(prompt_tokens[:, :-1], state)
    tokens = prompt_tokens[:, -1:]
    generated = []
    for _ in range(max_new_tokens):
        logits, state, _ = model(tokens, state)
        probs = F.softmax(logits[:, -1] / temperature, dim=-1)
        tokens = torch.multinomial(probs, num_samples=1)
        generated.append(tokens)
    model.train(was_training)
    return torch.cat([prompt_tokens, *generated], dim=1), state


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PHSN v0.1 on a character corpus")
    p.add_argument("--variant", choices=sorted(VARIANTS), default="phsn1")
    p.add_argument("--data", type=Path, default=None, help="text file; default: built-in corpus")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--pred-loss-weight", type=float, default=0.05)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument(
        "--reset-state",
        action="store_true",
        help="reset the state at the start of every chunk instead of carrying it",
    )
    p.add_argument(
        "--memory-init",
        default="random",
        choices=["random", "zero"],
        help="start-of-run memory: fixed-norm random (default) or zeros",
    )
    p.add_argument(
        "--memory-init-norm",
        type=float,
        default=1.0,
        help="Frobenius norm of each [n, d] memory slice when --memory-init=random",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--gen-tokens", type=int, default=200, help="tokens to sample after training")
    p.add_argument("--gen-temperature", type=float, default=0.8)
    p.add_argument("--prompt", type=str, default="The ")
    return p.parse_args(argv)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    text = args.data.read_text(encoding="utf-8") if args.data else BUILTIN_CORPUS
    vocab = CharVocab(text)
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    stream = SequentialStream(data, args.batch_size, args.block_size)

    config = build_config(args, len(vocab))
    model = PHSN(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state_mode = "reset" if args.reset_state else "carried"

    print(f"variant={args.variant} device={device} vocab={len(vocab)} corpus={len(text)} chars")
    print(f"parameters={n_params} state_mode={state_mode} seed={args.seed}")
    print(
        f"memory_init={config.memory_init}"
        + (f" norm={config.memory_init_norm}" if config.memory_init == "random" else "")
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.ckpt_dir / f"{args.variant}_{state_mode}_seed{args.seed}.jsonl"
    log_file = log_path.open("w", encoding="utf-8")

    # One initial state for the whole run, drawn from its own generator so it
    # does not depend on how many chunks preceded it. Carried and reset runs
    # therefore start from the same memory, and a wrap or a reset returns a
    # row to exactly that memory. The model never mutates its input state.
    initial_state = model.init_state(
        args.batch_size,
        device,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    )

    state = initial_state
    history: list[dict] = []
    tokens_done = 0
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        tokens, targets, wrapped = stream.next_batch()
        if args.reset_state or step == 1:
            state = initial_state
        else:
            state = reset_rows(state, wrapped, initial_state)
        tokens, targets = tokens.to(device), targets.to(device)

        logits, state, aux = model(tokens, state, return_aux=True)
        lm_loss = F.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            targets.reshape(-1),
        )
        total_loss = lm_loss + config.pred_loss_weight * aux["pred_loss"]
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"non-finite loss at step {step}")

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm_pre = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        # clip_grad_norm_ returns the norm it measured, before clipping; the
        # post-clip norm says whether the clip bound is what the optimizer sees.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        grad_norm_post = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads])
        )
        optimizer.step()

        # Truncated BPTT: the recurrent state carries values, not graph.
        state = detach_state(state)

        tokens_done += tokens.numel()
        elapsed = time.perf_counter() - t_start
        record = {
            "step": step,
            "variant": args.variant,
            "state_mode": state_mode,
            "memory_init": config.memory_init,
            "lm_loss": lm_loss.item(),
            "pred_loss": aux["pred_loss"].item(),
            "total_loss": total_loss.item(),
            "perplexity": math.exp(min(lm_loss.item(), 20.0)),
            "pred_error": aux["pred_error"].item(),
            "pred_error_active": aux["pred_error_active"].item(),
            "write_rate": aux["write_rate"].item(),
            "write_mass": aux["write_mass"].item(),
            "write_energy": aux["write_energy"].item(),
            "mean_gate": aux["mean_gate"].item(),
            "y_nonzero": aux["y_nonzero"].item(),
            "memory_norm": aux["memory_norm"].item(),
            "layer_memory_norms": aux["layer_memory_norms"].tolist(),
            "gradient_norm": grad_norm_pre.item(),
            "gradient_norm_pre_clip": grad_norm_pre.item(),
            "gradient_norm_post_clip": grad_norm_post.item(),
            "tokens_per_second": tokens_done / elapsed,
            "rows_reset": len(wrapped) if not args.reset_state else args.batch_size,
        }
        history.append(record)

        if step % args.log_every == 0 or step == 1:
            layers = " ".join(f"{v:.3f}" for v in record["layer_memory_norms"])
            print(
                f"step {step:4d} | lm {record['lm_loss']:.4f} | pred {record['pred_loss']:.5f} "
                f"| total {record['total_loss']:.4f} | ppl {record['perplexity']:.2f} "
                f"| err {record['pred_error']:.4f} | err+ {record['pred_error_active']:.4f} "
                f"| write {record['write_rate']:.4f} | mass {record['write_mass']:.4f} "
                f"| nrg {record['write_energy']:.4f} | gate {record['mean_gate']:.4f} "
                f"| ynz {record['y_nonzero']:.4f} | mem {record['memory_norm']:.3f} "
                f"[{layers}] | gnorm {record['gradient_norm_pre_clip']:.3f}"
                f"->{record['gradient_norm_post_clip']:.3f} "
                f"| {record['tokens_per_second']:.0f} tok/s | state={state_mode}"
            )
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(
                {
                    "step": step,
                    "variant": args.variant,
                    "state_mode": state_mode,
                    "config": asdict(config),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "stoi": vocab.stoi,
                    "itos": vocab.itos,
                    "metrics": record,
                },
                args.ckpt_dir / f"{args.variant}_{state_mode}_seed{args.seed}.pt",
            )

    log_file.close()

    def window_mean(key: str, records: list[dict]) -> float:
        return sum(r[key] for r in records) / max(len(records), 1)

    k = max(1, args.steps // 10)
    first, last = history[:k], history[-k:]
    summary_keys = (
        "lm_loss",
        "pred_loss",
        "pred_error",
        "pred_error_active",
        "write_rate",
        "write_mass",
        "write_energy",
        "memory_norm",
        "gradient_norm_pre_clip",
        "gradient_norm_post_clip",
    )
    print(f"first {k} steps: " + " ".join(f"{key} {window_mean(key, first):.5f}" for key in summary_keys))
    print(f"last  {k} steps: " + " ".join(f"{key} {window_mean(key, last):.5f}" for key in summary_keys))
    print(f"log: {log_path}")

    if args.gen_tokens > 0:
        prompt_ids = [vocab.stoi[ch] for ch in args.prompt if ch in vocab.stoi]
        if not prompt_ids:
            prompt_ids = [0]
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out, _ = generate(
            model,
            prompt,
            args.gen_tokens,
            temperature=args.gen_temperature,
        )
        print("--- sample ---")
        print(vocab.decode(out[0].tolist()))


if __name__ == "__main__":
    train(parse_args())
