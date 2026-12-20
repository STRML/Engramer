"""Fit, store and query a sparse suffix-to-logit memory."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import chain, islice
from operator import index as token_id
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from ._fit import count_transitions, fit_logits

if TYPE_CHECKING:
    from transformers import LogitsProcessor, PreTrainedModel, PreTrainedTokenizerBase

    from .lora import LoraExport

_FILENAME = "engramer.safetensors"


def _vocab_hash(tokenizer: PreTrainedTokenizerBase) -> str:
    vocab = json.dumps(tokenizer.get_vocab(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(vocab.encode()).hexdigest()


@dataclass(frozen=True)
class _Config:
    vocab_size: int
    min_order: int
    max_order: int
    l1: float
    min_count: int
    vocab_hash: str | None

    def __post_init__(self):
        for name in ("vocab_size", "min_order", "max_order", "min_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 2 <= self.vocab_size <= 2**31 - 1:
            raise ValueError("vocab_size must be between 2 and 2**31 - 1")
        if self.min_order > self.max_order:
            raise ValueError("min_order must be <= max_order")
        if isinstance(self.l1, bool) or not 0 < self.l1 < 1 or self.l1 / self.vocab_size == 0:
            raise ValueError("l1 must be between 0 and 1 and numerically resolvable")
        if self.vocab_hash is not None and not isinstance(self.vocab_hash, str):
            raise ValueError("vocab_hash must be a string or None")


def _is_hub_repo_id(value: str) -> bool:
    if (
        "\\" in value
        or value.endswith(".safetensors")
        or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", value, flags=re.ASCII)
    ):
        return False
    owner, repo = value.split("/", 1)
    if owner in {".", ".."} or repo in {".", ".."}:
        return False
    return not Path(owner).exists()


class EngramAdapter:
    """A frozen next-token logit correction, indexed by the longest known suffix."""

    def __init__(
        self,
        config: _Config,
        index: dict[tuple[int, ...], int],
        offsets: np.ndarray,
        tokens: np.ndarray,
        weights: np.ndarray,
    ):
        self.config = config
        self._index = index
        self._offsets = offsets
        self._tokens = tokens
        self._weights = weights

    @property
    def num_contexts(self) -> int:
        return len(self._index)

    @property
    def nnz(self) -> int:
        """Number of retained nonzero coefficients."""
        return len(self._weights)

    @classmethod
    def fit(
        cls,
        sequences: Iterable[Iterable[int]],
        *,
        vocab_size: int,
        min_order: int = 2,
        max_order: int = 5,
        l1: float = 0.05,
        min_count: int = 1,
        model: PreTrainedModel | None = None,
        batch_size: int = 16,
    ) -> EngramAdapter:
        """Fit separate documents of unpadded token IDs. Order counts prefix tokens."""
        if isinstance(l1, bool) or not np.isfinite(l1) or not 1e-12 <= float(l1) < 1:
            raise ValueError("l1 must be between 1e-12 and 1")
        config = _Config(vocab_size, min_order, max_order, float(l1), min_count, None)
        return cls._fit(sequences, config, model, batch_size)

    @classmethod
    def fit_texts(
        cls,
        texts: Iterable[str],
        tokenizer: PreTrainedTokenizerBase,
        *,
        min_order: int = 2,
        max_order: int = 5,
        l1: float = 0.05,
        min_count: int = 1,
        model: PreTrainedModel | None = None,
        batch_size: int = 16,
    ) -> EngramAdapter:
        """Tokenize each document independently, with no padding or added BOS/EOS."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("pass a collection of documents, e.g. [text]")
        if isinstance(l1, bool) or not np.isfinite(l1) or not 1e-12 <= float(l1) < 1:
            raise ValueError("l1 must be between 1e-12 and 1")
        config = _Config(
            len(tokenizer), min_order, max_order, float(l1), min_count, _vocab_hash(tokenizer)
        )

        def documents():
            iterator = iter(texts)
            while batch := list(islice(iterator, 256)):
                yield from tokenizer(batch, add_special_tokens=False)["input_ids"]

        return cls._fit(documents(), config, model, batch_size)

    @classmethod
    def _fit(
        cls, sequences: Iterable[Iterable[int]], config: _Config, model=None, batch_size=16
    ) -> EngramAdapter:
        table = count_transitions(
            sequences, config.vocab_size, config.min_order, config.max_order
        )
        if config.min_count > 1:
            table = {k: v for k, v in table.items() if sum(v.values()) >= config.min_count}
        if not table:
            raise ValueError("no training contexts, check sequence lengths and min_count")

        offsets = np.empty(len(table) + 1, dtype=np.int64)
        offsets[0] = 0
        offsets[1:] = np.cumsum([len(v) for v in table.values()], dtype=np.int64)
        tokens = np.fromiter(chain.from_iterable(table.values()), np.int32, count=offsets[-1])
        counts = np.fromiter(
            chain.from_iterable(v.values() for v in table.values()), np.int64, count=offsets[-1]
        )
        if model is None:
            weights = fit_logits(counts, offsets, config.vocab_size, config.l1)
        else:
            from .residual import fit_reference

            weights = fit_reference(table, model, config.vocab_size, config.l1, batch_size)
        keep = weights != 0
        # Remove empty rows as well, so a shorter, informative suffix can still match.
        sizes = np.add.reduceat(keep.astype(np.int64), offsets[:-1])
        index = {}
        for key, size in zip(table, sizes):
            if size:
                index[key] = len(index)
        offsets = np.concatenate(([0], np.cumsum(sizes[sizes > 0])))
        return cls(config, index, offsets, tokens[keep], weights[keep])

    def _match(self, ids: Sequence[int]) -> slice | None:
        tail = ids[-self.config.max_order :]
        if hasattr(tail, "tolist"):
            tail = tail.tolist()
        suffix = tuple(map(token_id, tail))
        for order in range(len(suffix), self.config.min_order - 1, -1):
            row = self._index.get(suffix[-order:])
            if row is not None:
                return slice(self._offsets[row], self._offsets[row + 1])
        return None

    def lookup(self, ids: Sequence[int]) -> dict[int, float]:
        """Map candidate token IDs to their unscaled additive logits, or {} on a miss."""
        match = self._match(ids)
        if match is None:
            return {}
        return dict(zip(self._tokens[match].tolist(), self._weights[match].tolist()))

    def _check_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        if len(tokenizer) != self.config.vocab_size or (
            self.config.vocab_hash is not None
            and _vocab_hash(tokenizer) != self.config.vocab_hash
        ):
            raise ValueError("tokenizer vocabulary differs from the training vocabulary")

    def logits_processor(
        self, *, strength: float = 1.0, tokenizer: PreTrainedTokenizerBase | None = None
    ) -> LogitsProcessor:
        """Build a processor for model.generate(logits_processor=[...])."""
        from .generation import EngramLogitsProcessor

        if tokenizer is not None:
            self._check_tokenizer(tokenizer)
        return EngramLogitsProcessor(self, strength)

    def save_lora_pretrained(
        self,
        directory: str | Path,
        model: PreTrainedModel,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        calibration_ids: Sequence[Sequence[int]] | None = None,
        rank: int = 8,
        strength: float = 1.0,
        ridge: float = 1e-3,
        max_contexts: int = 256,
        batch_size: int = 16,
        protection_ids: Sequence[Sequence[int]] | None = None,
        protection_weight: float = 1.0,
    ) -> LoraExport:
        """Approximate memory logits with a standalone PEFT LoRA on the output head.

        Pass an unadapted causal LM. Each unpadded calibration prompt contributes
        its final position. By default, sample stored suffixes deterministically.
        The result reports the effective rank, sample size and relative fit error.
        """
        if tokenizer is not None:
            self._check_tokenizer(tokenizer)
        from .lora import export_lora

        return export_lora(
            self,
            Path(directory),
            model,
            calibration_ids,
            rank,
            strength,
            ridge,
            max_contexts,
            batch_size,
            protection_ids,
            protection_weight,
        )

    def save_ssd_pretrained(self, directory: str | Path) -> None:
        """Write an indexed SQLite memory for disk-backed generation."""
        from .ssd import save_ssd

        save_ssd(self, directory)

    def save_pretrained(self, directory: str | Path) -> None:
        """Save just the adapter. The config travels inside the safetensors file."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        contexts = np.full((self.num_contexts, self.config.max_order), -1, dtype=np.int32)
        for key, row in self._index.items():
            contexts[row, -len(key) :] = key
        tensors = {
            "contexts": contexts,
            "offsets": self._offsets,
            "tokens": self._tokens,
            "weights": self._weights,
        }
        metadata = {"format": "engramer-v1", "config": json.dumps(asdict(self.config))}
        save_file(tensors, directory / _FILENAME, metadata=metadata)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> EngramAdapter:
        """Load a directory, a single file or a model repository on the HF Hub."""
        path = Path(path_or_repo_id)
        if path.is_dir():
            path = path / _FILENAME
        elif (
            isinstance(path_or_repo_id, str)
            and not path.exists()
            and not path.is_absolute()
            and _is_hub_repo_id(path_or_repo_id)
        ):
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    path_or_repo_id,
                    _FILENAME,
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "engramer-v1" or "config" not in meta:
                raise ValueError("expected an engramer-v1 checkpoint")
            try:
                raw_cfg = json.loads(meta["config"])
                if not isinstance(raw_cfg, dict):
                    raise TypeError("config must decode to an object")
                config = _Config(**raw_cfg)
                contexts = f.get_tensor("contexts")
                offsets = f.get_tensor("offsets")
                tokens = f.get_tensor("tokens")
                weights = f.get_tensor("weights")
            except (KeyError, TypeError, ValueError, SafetensorError) as exc:
                raise ValueError("invalid adapter checkpoint metadata or tensors") from exc

        if (
            contexts.dtype != np.int32
            or contexts.ndim != 2
            or contexts.shape[1] != config.max_order
            or offsets.dtype != np.int64
            or offsets.shape != (len(contexts) + 1,)
            or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1])
            or tokens.dtype != np.int32
            or tokens.shape != (offsets[-1],)
            or weights.dtype != np.float32
            or weights.shape != tokens.shape
            or np.any(contexts < -1)
            or np.any(contexts >= config.vocab_size)
            or np.any(tokens < 0)
            or np.any(tokens >= config.vocab_size)
            or not np.isfinite(weights).all()
            or np.any(weights == 0)
        ):
            raise ValueError("invalid adapter tensors")
        if len(tokens) > 1:
            row_ids = np.repeat(np.arange(len(contexts), dtype=np.int64), np.diff(offsets))
            packed = (row_ids << 32) | tokens.astype(np.int64)
            if len(np.unique(packed)) != len(packed):
                raise ValueError("invalid adapter tensors: duplicate token in row")
        index = {}
        for row, padded in enumerate(contexts.tolist()):
            key = tuple(padded[padded.count(-1) :])
            if -1 in key or len(key) < config.min_order or key in index:
                raise ValueError("invalid or duplicate context")
            index[key] = row
        adapter = cls(config, index, offsets, tokens, weights)
        if tokenizer is not None:
            adapter._check_tokenizer(tokenizer)
        return adapter
