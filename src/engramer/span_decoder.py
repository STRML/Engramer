"""Stateless beam-safe logits processor for gated multi-token answer spans."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

from .adapter import _vocab_hash
from .memory_store import MemoryRecord


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    return [int(t) for t in ids]


def bind_continuation_ids(
    tokenizer: Any,
    prompt_text: str,
    record: MemoryRecord,
) -> tuple[int, ...]:
    """Always verify/derive answer continuation token IDs against prompt_text + answer_text."""
    if not isinstance(prompt_text, str):
        raise TypeError("prompt_text must be a string")
    if not isinstance(record, MemoryRecord):
        raise TypeError("record must be a MemoryRecord")

    p_ids = _encode_ids(tokenizer, prompt_text)
    full_ids = _encode_ids(tokenizer, prompt_text + record.answer_text)
    if full_ids[: len(p_ids)] != p_ids:
        raise ValueError(
            "prompt tokenization boundary changed when concatenated with answer_text"
        )
    derived = tuple(full_ids[len(p_ids) :])
    if not derived:
        raise ValueError("derived continuation token sequence is empty")

    if (
        record.answer_token_ids
        and record.vocab_hash == _vocab_hash(tokenizer)
        and tuple(record.answer_token_ids) == derived
    ):
        return tuple(record.answer_token_ids)
    # Discard stale/mismatched cached IDs even if vocab_hash matches.
    return derived


def _validate_assignment(ids: Sequence[int], vocab_size: int) -> tuple[int, ...]:
    if isinstance(ids, (str, bytes)):
        raise ValueError("assignment must be a non-empty sequence of token IDs")
    out: list[int] = []
    for tok in ids:
        if isinstance(tok, bool) or not isinstance(tok, numbers.Integral):
            raise ValueError("answer token IDs must be Integral (not bool)")
        val = int(tok)
        if not (0 <= val < vocab_size):
            raise ValueError(f"answer token ID {val} out of range [0, {vocab_size})")
        out.append(val)
    if not out:
        raise ValueError("non-None assignment must contain at least one token ID")
    return tuple(out)


class GatedSpanLogitsProcessor:
    """Apply margin or probability-blend steering along verified answer spans.

    Keyed statelessly by each row's full prompt token tuple so beam reordering
    and pruning never corrupt steering assignments.
    """

    def __init__(
        self,
        prompt_ids: Any,
        assignments: Sequence[Sequence[int] | None],
        *,
        vocab_size: int,
        mode: str = "margin",
        margin: float = 3.0,
        max_boost: float = 12.0,
        blend_alpha: float = 0.0,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if mode not in ("margin", "blend"):
            raise ValueError("mode must be 'margin' or 'blend'")
        if isinstance(margin, bool) or not isinstance(margin, numbers.Real):
            raise ValueError("margin must be a finite real number >= 0.0")
        margin_f = float(margin)
        if not math.isfinite(margin_f) or margin_f < 0.0:
            raise ValueError("margin must be a finite real number >= 0.0")
        if isinstance(max_boost, bool) or not isinstance(max_boost, numbers.Real):
            raise ValueError("max_boost must be a finite real number >= 0.0")
        max_boost_f = float(max_boost)
        if not math.isfinite(max_boost_f) or max_boost_f < 0.0:
            raise ValueError("max_boost must be a finite real number >= 0.0")
        if isinstance(blend_alpha, bool) or not isinstance(blend_alpha, numbers.Real):
            raise ValueError("blend_alpha must be in [0.0, 1.0)")
        alpha_f = float(blend_alpha)
        if not math.isfinite(alpha_f) or not (0.0 <= alpha_f < 1.0):
            raise ValueError("blend_alpha must be in [0.0, 1.0)")

        prompt_rows = prompt_ids.tolist() if hasattr(prompt_ids, "tolist") else list(prompt_ids)
        if len(prompt_rows) != len(assignments):
            raise ValueError("prompt_ids and assignments must have the same length")
        if not prompt_rows:
            raise ValueError("prompt_ids must be non-empty")

        width = len(prompt_rows[0])
        if width < 1 or any(len(row) != width for row in prompt_rows):
            raise ValueError("all prompt_ids rows must have equal positive width")

        self.prompt_width = width
        self.vocab_size = vocab_size
        self.mode = mode
        self.margin = margin_f
        self.max_boost = max_boost_f
        self.blend_alpha = alpha_f

        paths: dict[tuple[int, ...], tuple[int, ...] | None] = {}
        for row, assignment in zip(prompt_rows, assignments, strict=True):
            key = tuple(int(t) for t in row)
            val = None if assignment is None else _validate_assignment(assignment, vocab_size)
            if key in paths and paths[key] != val:
                raise ValueError("conflicting assignments for identical prompt token sequence")
            paths[key] = val

        self._paths = paths
        non_none = [v for v in paths.values() if v is not None]
        self._all_none = not non_none
        self.max_len = max((len(v) for v in non_none), default=0)
        self._idle_skips = 0
        self._emitted_steps = 0
        self._diverged_rows = 0

    def stats(self) -> dict[str, int]:
        return {
            "idle_skips": self._idle_skips,
            "emitted_steps": self._emitted_steps,
            "diverged_rows": self._diverged_rows,
        }

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        step = input_ids.size(1) - self.prompt_width
        if (
            self._all_none
            or step < 0
            or step >= self.max_len
            or (self.mode == "blend" and self.blend_alpha == 0.0)
        ):
            self._idle_skips += 1
            return scores

        if scores.size(-1) < self.vocab_size:
            raise ValueError("model vocabulary is smaller than vocab_size")

        rows = input_ids.tolist()
        active: list[tuple[int, int]] = []
        for row_idx, row in enumerate(rows):
            key = tuple(row[: self.prompt_width])
            target = self._paths.get(key)
            if target is None or step >= len(target):
                continue
            if tuple(row[self.prompt_width :]) != target[:step]:
                self._diverged_rows += 1
                continue
            active.append((row_idx, target[step]))

        if not active:
            self._idle_skips += 1
            return scores

        import torch

        out = None
        if self.mode == "margin":
            for row_idx, tok in active:
                row_scores = scores[row_idx]
                cur_val = row_scores[tok]
                if not torch.isfinite(cur_val):
                    continue
                work = row_scores.clone()
                work[tok] = float("-inf")
                other_max = work.max()
                if torch.isnan(other_max) or other_max == float("-inf"):
                    continue
                cur_f = cur_val.float()
                other_f = other_max.float()
                desired = torch.maximum(cur_f, other_f + self.margin)
                adjusted = torch.minimum(desired, cur_f + self.max_boost)
                adj_cast = adjusted.to(scores.dtype)
                if not torch.isfinite(adj_cast):
                    continue
                if out is None:
                    out = scores.clone()
                out[row_idx, tok] = adj_cast
        else:
            log_1ma = math.log1p(-self.blend_alpha)
            log_a = math.log(self.blend_alpha)
            fmin = torch.finfo(scores.dtype).min
            for row_idx, tok in active:
                row_scores = scores[row_idx]
                cur_val = row_scores[tok]
                if not torch.isfinite(cur_val):
                    continue
                log_p = torch.log_softmax(row_scores.float(), dim=-1)
                blended = log_p + log_1ma
                log_a_t = torch.tensor(log_a, dtype=torch.float32, device=log_p.device)
                blended[tok] = torch.logaddexp(log_p[tok] + log_1ma, log_a_t)
                finite_mask = torch.isfinite(row_scores)
                clamped = torch.clamp(blended, min=fmin)
                if out is None:
                    out = scores.clone()
                out[row_idx] = torch.where(finite_mask, clamped.to(scores.dtype), row_scores)

        if out is None:
            self._idle_skips += 1
            return scores

        self._emitted_steps += 1
        return out
