"""Split-conformal abstention gate and lazy cross-encoder reranker."""

from __future__ import annotations

import json
import math
import numbers
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from .memory_store import MemoryRecord, MemoryStore

_GATE_FORMAT = "engramer-conformal-gate-1"
_NLI_LABELS = frozenset({"contradiction", "neutral", "entailment"})


def _is_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, numbers.Real)


def _norm_answer_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant in gate file: {token!r}")


def _resolve_nli_label_indices(id2label: Mapping[Any, Any]) -> tuple[int, int, int]:
    """Return (contradiction_idx, neutral_idx, entailment_idx) or raise ValueError."""
    if not isinstance(id2label, Mapping) or len(id2label) != 3:
        raise ValueError("NLI id2label must map exactly 3 indices to contradiction/neutral/entailment")
    normalized: dict[str, int] = {}
    seen_indices: set[int] = set()
    for raw_idx, raw_label in id2label.items():
        if isinstance(raw_idx, bool):
            raise ValueError("NLI id2label index must not be bool")
        if isinstance(raw_idx, int):
            idx = raw_idx
        elif isinstance(raw_idx, str) and raw_idx.isdigit():
            idx = int(raw_idx)
        else:
            raise ValueError(f"invalid NLI id2label index: {raw_idx!r}")
        if idx not in (0, 1, 2) or idx in seen_indices:
            raise ValueError(f"invalid or duplicate NLI id2label index: {raw_idx!r}")
        seen_indices.add(idx)

        if not isinstance(raw_label, str):
            raise ValueError(f"invalid NLI label type: {raw_label!r}")
        label = raw_label.strip().casefold()
        if label not in _NLI_LABELS or label in normalized:
            raise ValueError(f"unknown or ambiguous NLI label: {raw_label!r}")
        normalized[label] = idx

    if set(normalized) != _NLI_LABELS:
        raise ValueError("NLI id2label is missing required labels")
    return normalized["contradiction"], normalized["neutral"], normalized["entailment"]


@dataclass(frozen=True)
class RerankScore:
    """Pairwise reranker output: relevance score and contradiction probability in [0, 1]."""

    relevance: float
    contradiction: float = 0.0


class Reranker(Protocol):
    """Protocol for pairwise query-candidate rerankers."""

    scorer_id: str | None

    def score(self, query: str, candidates: Sequence[str]) -> list[RerankScore]: ...


def candidate_text(record: MemoryRecord) -> str:
    """Format a record for pairwise reranking."""
    return f"{record.canonical_text} {record.answer_text}".strip()


class CrossEncoderReranker:
    """Lazy-loading Hugging Face cross-encoder reranker (1-logit or 3-logit NLI)."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        revision: str | None = None,
        local_files_only: bool = False,
        max_length: int = 512,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ValueError("revision must be a non-empty string or None")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        self.model_name = model_name
        self.device = device
        self._explicit_revision = revision
        self._resolved_revision: str | None = revision
        self.local_files_only = bool(local_files_only)
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._num_labels: int | None = None
        self._nli_indices: tuple[int, int, int] | None = None

    @property
    def scorer_id(self) -> str:
        rev = self._resolved_revision if self._resolved_revision is not None else "default"
        return f"{self.model_name}@{rev}:len={self.max_length}"

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=self._explicit_revision,
            local_files_only=self.local_files_only,
            trust_remote_code=False,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            revision=self._explicit_revision,
            local_files_only=self.local_files_only,
            trust_remote_code=False,
            use_safetensors=True,
        )
        num_labels = int(getattr(model.config, "num_labels", 1))
        if num_labels == 3:
            id2label = getattr(model.config, "id2label", None)
            if not isinstance(id2label, Mapping):
                raise ValueError("3-logit NLI model is missing config.id2label")
            self._nli_indices = _resolve_nli_label_indices(id2label)
        elif num_labels == 1:
            self._nli_indices = None
        else:
            raise ValueError(f"unsupported cross-encoder num_labels={num_labels}")

        if self._resolved_revision is None:
            commit = getattr(model.config, "_commit_hash", None)
            if isinstance(commit, str) and commit.strip():
                self._resolved_revision = commit.strip()

        model.to(self.device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        self._num_labels = num_labels

    def score(self, query: str, candidates: Sequence[str]) -> list[RerankScore]:
        if not candidates:
            return []
        self._load()
        import torch

        inputs = self._tokenizer(
            [(query, c) for c in candidates],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits

        if self._num_labels == 1:
            vals = logits.squeeze(-1).float().cpu().tolist()
            if isinstance(vals, float):
                vals = [vals]
            return [RerankScore(relevance=float(v), contradiction=0.0) for v in vals]

        assert self._nli_indices is not None
        con_idx, _neu_idx, ent_idx = self._nli_indices
        probs = torch.softmax(logits.float(), dim=-1).cpu()
        return [
            RerankScore(
                relevance=float(probs[i, ent_idx]),
                contradiction=float(probs[i, con_idx]),
            )
            for i in range(probs.size(0))
        ]


@dataclass(frozen=True)
class ConformalDecision:
    """Decision returned by ConformalGate.decide / retrieve_and_gate."""

    accepted: bool
    record_id: str | None
    revision: int | None
    score: float
    margin: float
    contradiction: float
    reason: str


class ConformalGate:
    """Split-conformal abstention gate bound to a corpus digest and scorer ID."""

    def __init__(
        self,
        threshold: float,
        *,
        min_margin: float = 0.0,
        max_contradiction: float = 0.5,
        alpha: float | None = None,
        corpus_digest: str | None = None,
        scorer_id: str | None = None,
    ) -> None:
        if not _is_real(threshold):
            raise ValueError("threshold must be a real number or +inf")
        thr = float(threshold)
        if math.isnan(thr) or thr == -math.inf:
            raise ValueError("threshold must be finite or +inf")

        if not _is_real(min_margin):
            raise ValueError("min_margin must be a finite real number >= 0.0")
        mm = float(min_margin)
        if not math.isfinite(mm) or mm < 0.0:
            raise ValueError("min_margin must be a finite real number >= 0.0")

        if not _is_real(max_contradiction):
            raise ValueError("max_contradiction must be in [0.0, 1.0]")
        mc = float(max_contradiction)
        if not math.isfinite(mc) or not (0.0 <= mc <= 1.0):
            raise ValueError("max_contradiction must be in [0.0, 1.0]")

        al: float | None = None
        if alpha is not None:
            if not _is_real(alpha):
                raise ValueError("alpha must be in (0.0, 1.0)")
            al = float(alpha)
            if not math.isfinite(al) or not (0.0 < al < 1.0):
                raise ValueError("alpha must be in (0.0, 1.0)")

        if corpus_digest is not None and (
            not isinstance(corpus_digest, str) or not corpus_digest
        ):
            raise ValueError("corpus_digest must be a non-empty string or None")
        if scorer_id is not None and (not isinstance(scorer_id, str) or not scorer_id):
            raise ValueError("scorer_id must be a non-empty string or None")

        self.threshold = thr
        self.min_margin = mm
        self.max_contradiction = mc
        self.alpha = al
        self.corpus_digest = corpus_digest
        self.scorer_id = scorer_id

    @classmethod
    def calibrate(
        cls,
        oos_scores: Sequence[float],
        *,
        alpha: float = 0.05,
        min_margin: float = 0.0,
        max_contradiction: float = 0.5,
        corpus_digest: str | None = None,
        scorer_id: str | None = None,
    ) -> ConformalGate:
        """Fit a finite-sample split-conformal threshold for strict-`>` acceptance."""
        if not _is_real(alpha):
            raise ValueError("alpha must be in (0.0, 1.0)")
        al = float(alpha)
        if not math.isfinite(al) or not (0.0 < al < 1.0):
            raise ValueError("alpha must be in (0.0, 1.0)")

        scores: list[float] = []
        for s in oos_scores:
            if not _is_real(s):
                raise ValueError("oos_scores must contain finite real numbers")
            sf = float(s)
            if not math.isfinite(sf):
                raise ValueError("oos_scores must contain finite real numbers")
            scores.append(sf)

        m = len(scores)
        k = math.ceil((Decimal("1") - Decimal(str(al))) * Decimal(m + 1))
        if m == 0 or k > m:
            threshold = math.inf
        else:
            threshold = sorted(scores)[k - 1]

        return cls(
            threshold,
            min_margin=min_margin,
            max_contradiction=max_contradiction,
            alpha=al,
            corpus_digest=corpus_digest,
            scorer_id=scorer_id,
        )

    def decide(
        self,
        ranked: Sequence[tuple[str, RerankScore]],
        *,
        answer_keys: Mapping[str, str] | None = None,
        current_corpus_digest: str | None = None,
        current_scorer_id: str | None = None,
        revisions: Mapping[str, int] | None = None,
    ) -> ConformalDecision:
        """Accept or abstain on candidate reranker scores with fail-closed checks."""
        if self.corpus_digest is not None and (
            current_corpus_digest is None or current_corpus_digest != self.corpus_digest
        ):
            return ConformalDecision(
                accepted=False,
                record_id=None,
                revision=None,
                score=-math.inf,
                margin=0.0,
                contradiction=0.0,
                reason="stale_calibration",
            )
        if self.scorer_id is not None and (
            current_scorer_id is None or current_scorer_id != self.scorer_id
        ):
            return ConformalDecision(
                accepted=False,
                record_id=None,
                revision=None,
                score=-math.inf,
                margin=0.0,
                contradiction=0.0,
                reason="stale_calibration",
            )

        if not ranked:
            return ConformalDecision(
                accepted=False,
                record_id=None,
                revision=None,
                score=-math.inf,
                margin=0.0,
                contradiction=0.0,
                reason="no_candidates",
            )

        seen_ids: set[str] = set()
        validated: list[tuple[str, float, float]] = []
        for record_id, rs in ranked:
            if not isinstance(record_id, str) or not record_id:
                raise ValueError("record_id must be a non-empty string")
            if record_id in seen_ids:
                raise ValueError(f"duplicate record_id in ranked candidates: {record_id!r}")
            seen_ids.add(record_id)
            if not _is_real(rs.relevance) or not _is_real(rs.contradiction):
                raise ValueError("rerank scores must be real numbers")
            rel = float(rs.relevance)
            con = float(rs.contradiction)
            if not math.isfinite(rel) or not math.isfinite(con):
                raise ValueError("rerank scores must be finite")
            if not (0.0 <= con <= 1.0):
                raise ValueError("contradiction score must be in [0.0, 1.0]")
            validated.append((record_id, rel, con))

        validated.sort(key=lambda item: (-item[1], item[0]))
        top_id, top_rel, top_con = validated[0]
        top_rev = None if revisions is None else revisions.get(top_id)

        best_other_rel: float | None = None
        if answer_keys is None:
            if len(validated) > 1:
                best_other_rel = validated[1][1]
        else:
            top_key = _norm_answer_key(answer_keys[top_id]) if top_id in answer_keys else top_id
            for cand_id, cand_rel, _cand_con in validated[1:]:
                cand_key = (
                    _norm_answer_key(answer_keys[cand_id])
                    if cand_id in answer_keys
                    else cand_id
                )
                if cand_key != top_key:
                    best_other_rel = cand_rel
                    break

        margin = math.inf if best_other_rel is None else (top_rel - best_other_rel)

        if not (top_rel > self.threshold):
            return ConformalDecision(
                accepted=False,
                record_id=top_id,
                revision=top_rev,
                score=top_rel,
                margin=margin,
                contradiction=top_con,
                reason="below_threshold",
            )
        if not (top_con < self.max_contradiction):
            return ConformalDecision(
                accepted=False,
                record_id=top_id,
                revision=top_rev,
                score=top_rel,
                margin=margin,
                contradiction=top_con,
                reason="contradicted",
            )
        if self.min_margin == 0.0:
            margin_ok = margin > 0.0
        else:
            margin_ok = margin >= self.min_margin
        if not margin_ok:
            return ConformalDecision(
                accepted=False,
                record_id=top_id,
                revision=top_rev,
                score=top_rel,
                margin=margin,
                contradiction=top_con,
                reason="insufficient_margin",
            )

        return ConformalDecision(
            accepted=True,
            record_id=top_id,
            revision=top_rev,
            score=top_rel,
            margin=margin,
            contradiction=top_con,
            reason="accepted",
        )

    def save(self, path: str | Path) -> None:
        """Persist gate configuration as strict JSON."""
        payload = {
            "format": _GATE_FORMAT,
            "threshold": "inf" if math.isinf(self.threshold) else self.threshold,
            "min_margin": self.min_margin,
            "max_contradiction": self.max_contradiction,
            "alpha": self.alpha,
            "corpus_digest": self.corpus_digest,
            "scorer_id": self.scorer_id,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> ConformalGate:
        """Load gate configuration strictly, rejecting NaN/Infinity/-Infinity tokens."""
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw, parse_constant=_reject_json_constant)
        if not isinstance(data, dict):
            raise ValueError("gate file must contain a JSON object")
        if data.get("format") != _GATE_FORMAT:
            raise ValueError(f"unsupported gate format: {data.get('format')!r}")

        required_keys = {
            "format",
            "threshold",
            "min_margin",
            "max_contradiction",
            "alpha",
            "corpus_digest",
            "scorer_id",
        }
        if not required_keys.issubset(data):
            missing = sorted(required_keys - set(data))
            raise ValueError(f"gate file missing keys: {missing}")

        raw_thr = data["threshold"]
        if raw_thr == "inf":
            thr = math.inf
        elif _is_real(raw_thr) and math.isfinite(float(raw_thr)):
            thr = float(raw_thr)
        else:
            raise ValueError(f"invalid threshold in gate file: {raw_thr!r}")

        return cls(
            thr,
            min_margin=data["min_margin"],
            max_contradiction=data["max_contradiction"],
            alpha=data["alpha"],
            corpus_digest=data["corpus_digest"],
            scorer_id=data["scorer_id"],
        )


def retrieve_and_gate(
    store: MemoryStore,
    query: str,
    reranker: Reranker,
    gate: ConformalGate,
    *,
    top_k: int = 8,
    query_vec: Any | None = None,
    now: float | None = None,
    clock: Callable[[], float] = time.time,
) -> tuple[ConformalDecision, MemoryRecord | None]:
    """Retrieve candidates, rerank, apply conformal gate, and re-verify freshness."""
    read_now = clock() if now is None else now
    hits = store.search(query, query_vec=query_vec, top_k=top_k, now=read_now)
    current_corpus_digest = store.corpus_digest(
        top_k=top_k, dense_enabled=query_vec is not None
    )
    current_scorer_id = getattr(reranker, "scorer_id", None)

    if not hits:
        decision = gate.decide(
            [],
            current_corpus_digest=current_corpus_digest,
            current_scorer_id=current_scorer_id,
        )
        return decision, None

    candidates = [candidate_text(h.record) for h in hits]
    scores = reranker.score(query, candidates)
    if len(scores) != len(hits):
        raise ValueError(
            f"reranker returned {len(scores)} scores for {len(hits)} candidates"
        )

    ranked = [(h.record.record_id, s) for h, s in zip(hits, scores, strict=True)]
    answer_keys = {h.record.record_id: h.record.answer_text for h in hits}
    revisions = {h.record.record_id: h.record.revision for h in hits}

    decision = gate.decide(
        ranked,
        answer_keys=answer_keys,
        current_corpus_digest=current_corpus_digest,
        current_scorer_id=current_scorer_id,
        revisions=revisions,
    )
    if not decision.accepted or decision.record_id is None:
        return decision, None

    fresh = store.get(decision.record_id, now=clock())
    if fresh is None or fresh.revision != decision.revision:
        return (
            ConformalDecision(
                accepted=False,
                record_id=decision.record_id,
                revision=decision.revision,
                score=decision.score,
                margin=decision.margin,
                contradiction=decision.contradiction,
                reason="expired_or_stale",
            ),
            None,
        )
    return decision, fresh
