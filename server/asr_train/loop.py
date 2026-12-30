"""LoRA training loop for Whisper with the label format Whisper expects."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Callable

DECODE_FORMAT = "notimestamps"
TRAIN_SEED = 3407
VALIDATION_SHARE = 0.10
MIN_CLIPS_FOR_VALIDATION = 50


def build_labels(tokenizer: Any, text: str) -> tuple[list[int], list[int]]:
    """Decoder inputs and targets: prefix with no-timestamps, text after a space."""
    prefix = list(tokenizer.sot_sequence_including_notimestamps)
    clean = " ".join(str(text or "").split())
    tokens = list(tokenizer.encode(" " + clean)) if clean else []
    inputs = prefix + tokens
    targets = [-100] * (len(prefix) - 1) + tokens + [int(tokenizer.eot)]
    return inputs, targets


def pass_order(count: int, pass_index: int, seed: int = TRAIN_SEED) -> list[int]:
    order = list(range(count))
    random.Random(seed + pass_index).shuffle(order)
    return order


def steps_per_pass(count: int, accum: int) -> int:
    return max(1, -(-int(count) // max(1, int(accum))))


def learning_rate_at(step: int, total: int, peak: float) -> float:
    """Linear warmup over the first tenth, then cosine decay to zero."""
    warmup = max(1, total // 10)
    if step < warmup:
        return peak * (step + 1) / warmup
    span = max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / span)))


def split_validation(
    samples: list[dict[str, Any]], share: float = VALIDATION_SHARE
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out whole calls, chosen by a stable hash of the call id."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        groups.setdefault(str(sample.get("call_id") or sample.get("id") or ""), []).append(sample)
    if len(samples) < MIN_CLIPS_FOR_VALIDATION or len(groups) < 5:
        return list(samples), []
    target = max(1, round(len(samples) * share))
    chosen: set[str] = set()
    taken = 0
    for call in sorted(groups, key=lambda c: hashlib.sha1(c.encode()).hexdigest()):
        if taken >= target:
            break
        size = len(groups[call])
        # One large call would make the validation set a single speaker.
        if size > max(1, target // 2) or taken + size > target * 1.2:
            continue
        chosen.add(call)
        taken += size
    key = lambda s: str(s.get("call_id") or s.get("id") or "")
    return [s for s in samples if key(s) not in chosen], [s for s in samples if key(s) in chosen]


def run_passes(
    backend: Any,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    *,
    passes: int,
    accum: int,
    peak_lr: float,
    on_step: Callable[[int, int, float, float], None] | None = None,
    on_pass: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train and leave the backend holding the weights of the best pass."""
    total = passes * steps_per_pass(len(train), accum)
    step = 0
    running = 0.0
    clip_losses: dict[int, list[float]] = {i: [] for i in range(len(train))}
    history: list[dict[str, Any]] = []
    best: tuple[float, int, Any] | None = None

    def validate() -> float | None:
        if not validation:
            return None
        values = [float(backend.eval_loss(s)) for s in validation]
        value = sum(values) / len(values)
        if not math.isfinite(value):
            raise RuntimeError("loss האימות אינו תקין")
        return value

    initial = validate()
    for p in range(passes):
        order = pass_order(len(train), p)
        seen: list[float] = []
        for start in range(0, len(order), accum):
            batch: list[float] = []
            for index in order[start : start + accum]:
                loss = float(backend.accumulate(train[index]))
                if not math.isfinite(loss):
                    raise RuntimeError(f"loss לא תקין בצעד {step + 1}")
                clip_losses[index].append(round(loss, 4))
                batch.append(loss)
            backend.update(len(batch), learning_rate_at(step, total, peak_lr))
            step += 1
            mean = sum(batch) / len(batch)
            running += mean
            seen.extend(batch)
            if on_step:
                on_step(step, total, mean, running / step)
        row = {"pass": p + 1, "train_loss": round(sum(seen) / len(seen), 4), "val_loss": None}
        value = validate()
        if value is not None:
            row["val_loss"] = round(value, 4)
            if best is None or value < best[0]:
                best = (value, p + 1, backend.snapshot())
        history.append(row)
        if on_pass:
            on_pass(row)
    chosen = passes
    if best is not None:
        chosen = best[1]
        if chosen != passes:
            backend.restore(best[2])
    return {
        "steps": total,
        "initial_val_loss": None if initial is None else round(initial, 4),
        "passes": history,
        "best_pass": chosen,
        "clip_losses": [clip_losses[i] for i in range(len(train))],
    }


class MlxBackend:
    def __init__(self, wrapper: Any, processor: Any, *, language: str = "he", weight_decay: float = 0.01):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map
        from mlx_tune._perf import compiled_step, configure_wired_limit

        self.mx, self.tree_map = mx, tree_map
        configure_wired_limit()
        if wrapper.lora_enabled and not wrapper._lora_applied:
            wrapper._apply_lora()
        self.model = wrapper.model
        self.model.train()
        self.processor = processor
        self.n_mels = wrapper.n_mels
        self.tokenizer = processor.get_tokenizer(language=language, task="transcribe")
        self.optimizer = optim.AdamW(learning_rate=0.0, weight_decay=weight_decay)
        self.grads = None

        def loss_fn(model, mel, inputs, targets):
            logits = model(mel, inputs).astype(mx.float32)
            mask = (targets != -100).astype(mx.float32)
            safe = mx.where(targets != -100, targets, 0)
            ce = nn.losses.cross_entropy(logits, safe, reduction="none")
            return (ce * mask).sum() / mx.maximum(mask.sum(), 1)

        self.loss_fn = loss_fn
        grad_fn = nn.value_and_grad(self.model, loss_fn)
        state = [self.model.state, mx.random.state]
        self.state = state
        self.grad_fn = compiled_step(lambda m, i, t: grad_fn(self.model, m, i, t), state)

    def _batch(self, sample: dict[str, Any]):
        cached = sample.get("_batch")
        if cached is None:
            inputs, targets = build_labels(self.tokenizer, sample.get("sentence") or "")
            pad = min(448, -(-len(inputs) // 64) * 64) - len(inputs)
            eot = int(self.tokenizer.eot)
            mel = self.processor.compute_mel(sample["waveform"], n_mels=self.n_mels)
            cached = (
                mel[None].astype(self.model.dtype),
                self.mx.array([inputs + [eot] * pad]),
                self.mx.array([targets + [-100] * pad]),
            )
            self.mx.eval(*cached)
            sample["_batch"] = cached
        return cached

    def accumulate(self, sample: dict[str, Any]) -> float:
        loss, grads = self.grad_fn(*self._batch(sample))
        self.grads = grads if self.grads is None else self.tree_map(lambda a, b: a + b, self.grads, grads)
        self.mx.eval(loss, self.grads)
        return float(loss.item())

    def update(self, count: int, lr: float) -> None:
        self.optimizer.learning_rate = lr
        self.optimizer.update(self.model, self.tree_map(lambda g: g / count, self.grads))
        self.grads = None
        self.mx.eval(self.model.trainable_parameters(), self.optimizer.state)

    def eval_loss(self, sample: dict[str, Any]) -> float:
        return float(self.loss_fn(self.model, *self._batch(sample)).item())

    def snapshot(self):
        copy = self.tree_map(lambda w: w + 0, self.model.trainable_parameters())
        self.mx.eval(copy)
        return copy

    def restore(self, weights) -> None:
        self.model.update(weights)
        self.mx.eval(self.model.trainable_parameters())
