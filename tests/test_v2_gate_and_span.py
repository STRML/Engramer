"""Tests for engramer.conformal_gate and engramer.span_decoder."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch

from engramer.adapter import _vocab_hash
from engramer.conformal_gate import (
    ConformalGate,
    CrossEncoderReranker,
    RerankScore,
    _resolve_nli_label_indices,
    retrieve_and_gate,
)
from engramer.memory_store import MemoryRecord, MemoryStore
from engramer.span_decoder import GatedSpanLogitsProcessor, bind_continuation_ids


class _FakeTokenizer:
    """Minimal word/space tokenizer with stable get_vocab()."""

    def __init__(self, vocab: dict[str, int]):
        self._vocab = dict(vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for tok in sorted(self._vocab, key=len, reverse=True):
                if text.startswith(tok, i):
                    matched = tok
                    break
            if matched is None:
                raise KeyError(f"cannot tokenize at {text[i:]!r}")
            ids.append(self._vocab[matched])
            i += len(matched)
        return {"input_ids": ids}


class _FakeReranker:
    def __init__(self, scores: list[RerankScore], scorer_id: str | None = "fake@v1:len=512", on_score=None):
        self._scores = scores
        self.scorer_id = scorer_id
        self._on_score = on_score

    def score(self, query: str, candidates):
        del query, candidates
        if self._on_score is not None:
            self._on_score()
        return list(self._scores)


def test_split_conformal_strict_gt_and_rank_bounds():
    # 19 OOS maxima at 0.8, alpha=0.05 -> k = ceil(0.95 * 20) = 19 -> threshold = 0.8
    gate = ConformalGate.calibrate([0.8] * 19, alpha=0.05)
    assert gate.threshold == 0.8

    # Strict `>` guarantees 0% false accepts on exact tie (0.8, 0.1).
    dec_tie = gate.decide([("oos", RerankScore(0.8, 0.1))])
    assert not dec_tie.accepted
    assert dec_tie.reason == "below_threshold"

    dec_above = gate.decide([("id", RerankScore(0.8001, 0.1))])
    assert dec_above.accepted
    assert dec_above.reason == "accepted"

    # k > m -> +inf (always abstain).
    gate_inf = ConformalGate.calibrate([0.9] * 18, alpha=0.05)
    assert math.isinf(gate_inf.threshold) and gate_inf.threshold > 0
    assert not gate_inf.decide([("x", RerankScore(1e9, 0.0))]).accepted

    # Exact Decimal arithmetic avoids IEEE-754 ceil overshoot on (1 - 0.1) * 10 = 9.
    gate_dec = ConformalGate.calibrate([float(i) / 10.0 for i in range(1, 10)], alpha=0.1)
    assert gate_dec.threshold == 0.9


def test_decide_ties_corroboration_and_unsorted_input():
    gate = ConformalGate(0.5, min_margin=0.0, max_contradiction=0.5)

    # Equal distinct-answer tie rejected.
    dec = gate.decide(
        [("a", RerankScore(0.9, 0.0)), ("b", RerankScore(0.9, 0.0))],
        answer_keys={"a": "Tokyo", "b": "Paris"},
    )
    assert not dec.accepted
    assert dec.reason == "insufficient_margin"

    # Corroborating answer_keys do not self-veto.
    dec_corr = gate.decide(
        [("a", RerankScore(0.9, 0.0)), ("b", RerankScore(0.9, 0.0)), ("c", RerankScore(0.4, 0.0))],
        answer_keys={"a": " New   Tokyo ", "b": "new tokyo", "c": "Paris"},
    )
    assert dec_corr.accepted
    assert math.isclose(dec_corr.margin, 0.5)

    # Unsorted input still finds the true top candidate and close competitor.
    gate_m = ConformalGate(0.5, min_margin=0.2, max_contradiction=0.5)
    dec_unsorted = gate_m.decide(
        [("low", RerankScore(0.1, 0.0)), ("close", RerankScore(0.85, 0.0)), ("top", RerankScore(0.9, 0.0))],
        answer_keys={"low": "c", "close": "b", "top": "a"},
    )
    assert not dec_unsorted.accepted
    assert dec_unsorted.record_id == "top"
    assert dec_unsorted.reason == "insufficient_margin"


def test_gate_binding_stale_calibration_and_max_length():
    r1 = CrossEncoderReranker("org/reranker", revision="abc123", max_length=256)
    r2 = CrossEncoderReranker("org/reranker", revision="abc123", max_length=512)
    assert r1.scorer_id == "org/reranker@abc123:len=256"
    assert r2.scorer_id == "org/reranker@abc123:len=512"
    assert r1.scorer_id != r2.scorer_id

    gate = ConformalGate(0.5, corpus_digest="dig1", scorer_id=r1.scorer_id)
    assert gate.decide(
        [("x", RerankScore(0.9, 0.0))],
        current_corpus_digest="dig1",
        current_scorer_id=r1.scorer_id,
    ).accepted

    # Missing or mismatched corpus_digest fails closed.
    for d in (None, "dig2"):
        dec = gate.decide(
            [("x", RerankScore(0.9, 0.0))],
            current_corpus_digest=d,
            current_scorer_id=r1.scorer_id,
        )
        assert not dec.accepted and dec.reason == "stale_calibration"

    # Changing ONLY max_length fails closed as stale_calibration.
    dec_len = gate.decide(
        [("x", RerankScore(0.9, 0.0))],
        current_corpus_digest="dig1",
        current_scorer_id=r2.scorer_id,
    )
    assert not dec_len.accepted and dec_len.reason == "stale_calibration"

    # Missing scorer_id fails closed.
    dec_none = gate.decide(
        [("x", RerankScore(0.9, 0.0))],
        current_corpus_digest="dig1",
        current_scorer_id=None,
    )
    assert not dec_none.accepted and dec_none.reason == "stale_calibration"


def test_retrieve_and_gate_rechecks_clock_expiry():
    now_box = [100.0]

    def fake_clock() -> float:
        return now_box[0]

    with MemoryStore(":memory:") as store:
        store.put(MemoryRecord("r1", "office 042 code", "amber", ttl_s=10.0), now=100.0)
        digest = store.corpus_digest(top_k=8, dense_enabled=False)
        gate = ConformalGate(0.5, corpus_digest=digest, scorer_id="fake@v1:len=512")

        def advance_past_ttl():
            now_box[0] = 115.0

        reranker = _FakeReranker([RerankScore(0.95, 0.0)], on_score=advance_past_ttl)
        dec, rec = retrieve_and_gate(store, "office 042", reranker, gate, top_k=8, clock=fake_clock)
        assert not dec.accepted
        assert dec.reason == "expired_or_stale"
        assert rec is None


def test_gate_save_load_strict_json(tmp_path):
    p = tmp_path / "gate.json"
    gate = ConformalGate(math.inf, min_margin=0.1, max_contradiction=0.4, alpha=0.05, corpus_digest="d", scorer_id="s")
    gate.save(p)
    raw = json.loads(p.read_text())
    assert raw["threshold"] == "inf"
    loaded = ConformalGate.load(p)
    assert loaded.threshold == math.inf
    assert loaded.corpus_digest == "d"
    assert loaded.scorer_id == "s"

    for bad_token in ("NaN", "Infinity", "-Infinity"):
        bad = tmp_path / f"bad_{bad_token}.json"
        bad.write_text(p.read_text().replace('"inf"', bad_token))
        with pytest.raises(ValueError):
            ConformalGate.load(bad)


def test_nli_id2label_resolution_and_softmax():
    assert _resolve_nli_label_indices({0: "CONTRADICTION", 1: "Neutral", 2: "entailment"}) == (0, 1, 2)
    assert _resolve_nli_label_indices({"0": "entailment", "1": "neutral", "2": "contradiction"}) == (2, 1, 0)

    for bad in (
        {0: "entailment", 1: "other", 2: "contradiction"},
        {0: "entailment", 1: "entailment", 2: "contradiction"},
        {0: "entailment", 1: "neutral"},
    ):
        with pytest.raises(ValueError):
            _resolve_nli_label_indices(bad)

    reranker = CrossEncoderReranker("fake-nli", revision="r1", max_length=128)
    reranker._num_labels = 3
    reranker._nli_indices = (2, 1, 0)  # entail=0, neutral=1, contradiction=2

    def fake_tok(pairs, **kwargs):
        del kwargs
        return {"input_ids": torch.zeros((len(pairs), 2), dtype=torch.long)}

    class _FakeModel:
        def __call__(self, **inputs):
            del inputs
            return SimpleNamespace(logits=torch.tensor([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]]))

    reranker._tokenizer = fake_tok
    reranker._model = _FakeModel()
    out = reranker.score("q", ["c1", "c2"])
    assert out[0].relevance > 0.8 and out[0].contradiction < 0.1
    assert out[1].contradiction > 0.8 and out[1].relevance < 0.1


def test_bind_continuation_ids_verifies_same_vocab_edit_and_bpe_space():
    tok = _FakeTokenizer(
        {
            "City:": 0,
            " New": 1,
            " North": 2,
            " Town": 3,
            " Bay": 4,
        }
    )
    vh = _vocab_hash(tok)

    # Matching cache passes through.
    rec_ok = MemoryRecord(
        "r1",
        "city",
        " New North Town",
        answer_token_ids=(1, 2, 3),
        vocab_hash=vh,
    )
    assert bind_continuation_ids(tok, "City:", rec_ok) == (1, 2, 3)

    # Same vocab_hash, edited answer_text ("New North Town" -> "New North Bay"): stale cache discarded!
    rec_edited = MemoryRecord(
        "r1",
        "city",
        " New North Bay",
        answer_token_ids=(1, 2, 3),
        vocab_hash=vh,
    )
    assert bind_continuation_ids(tok, "City:", rec_edited) == (1, 2, 4)

    # Empty answer raises ValueError.
    rec_empty = MemoryRecord("r2", "city", "")
    with pytest.raises(ValueError, match="empty"):
        bind_continuation_ids(tok, "City:", rec_empty)


def test_span_decoder_fast_path_validation_and_caps():
    prompts = torch.tensor([[1, 2], [3, 4]])

    # All-None fast path returns exact object.
    proc_none = GatedSpanLogitsProcessor(prompts, [None, None], vocab_size=10)
    scores = torch.zeros((2, 10))
    assert proc_none(prompts, scores) is scores
    assert proc_none.stats()["idle_skips"] == 1

    # blend_alpha == 0.0 fast path returns exact object.
    proc_zero_blend = GatedSpanLogitsProcessor(
        prompts, [(5, 6), None], vocab_size=10, mode="blend", blend_alpha=0.0
    )
    assert proc_zero_blend(prompts, scores) is scores

    # Step out of range fast path.
    proc_active = GatedSpanLogitsProcessor(prompts, [(5,), None], vocab_size=10)
    step1 = torch.tensor([[1, 2, 5], [3, 4, 0]])
    assert proc_active(step1, scores) is scores

    # Input validation.
    with pytest.raises(ValueError):
        GatedSpanLogitsProcessor(prompts, [(), None], vocab_size=10)
    with pytest.raises(ValueError):
        GatedSpanLogitsProcessor(prompts, [(-1,), None], vocab_size=10)
    with pytest.raises(ValueError):
        GatedSpanLogitsProcessor(prompts, [(10,), None], vocab_size=10)
    with pytest.raises(ValueError):
        GatedSpanLogitsProcessor(prompts, [(True,), None], vocab_size=10)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="conflicting"):
        GatedSpanLogitsProcessor([[1, 2], [1, 2]], [(5,), (6,)], vocab_size=10)

    # max_boost cap and -inf mask preservation.
    proc_cap = GatedSpanLogitsProcessor(
        [[1, 2], [3, 4]], [(5,), (6,)], vocab_size=10, mode="margin", margin=5.0, max_boost=4.0
    )
    s_cap = torch.tensor(
        [
            [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("-inf"), 0.0, 0.0, 0.0],
        ]
    )
    out = proc_cap(prompts, s_cap)
    assert torch.isclose(out[0, 5], torch.tensor(4.0))
    assert out[1, 6] == float("-inf")

    # fp16 blend safety (no NaN / -inf on finite logits).
    proc_blend = GatedSpanLogitsProcessor(
        [[1, 2]], [(3,)], vocab_size=8, mode="blend", blend_alpha=0.5
    )
    s_fp16 = torch.tensor([[10.0, -10.0, 0.0, -5.0, 2.0, -50.0, 1.0, 0.0]], dtype=torch.float16)
    out_fp16 = proc_blend(torch.tensor([[1, 2]]), s_fp16)
    assert torch.all(torch.isfinite(out_fp16))
    assert int(out_fp16.argmax(dim=-1).item()) == 3


def test_span_decoder_recovery_oos_and_beam_reorder():
    # 64 ID prompts recover 3-token spans 64/64; 64 OOS prompts flip 0/64.
    vocab_size = 200
    id_prompts = [[i, 190] for i in range(64)]
    oos_prompts = [[i + 64, 190] for i in range(64)]
    targets = [(150 + (i % 10), 160 + (i % 10), 170 + (i % 10)) for i in range(64)]

    proc = GatedSpanLogitsProcessor(
        id_prompts + oos_prompts,
        targets + [None] * 64,
        vocab_size=vocab_size,
        mode="margin",
        margin=3.0,
        max_boost=12.0,
    )
    input_ids = torch.tensor(id_prompts + oos_prompts, dtype=torch.long)
    base_next = torch.full((128, vocab_size), -1.0)
    base_next[:, 180] = 2.0  # model prefers token 180

    for _step in range(3):
        logits = proc(input_ids, base_next.clone())
        nxt = logits.argmax(dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, nxt], dim=1)

    for i in range(64):
        assert tuple(input_ids[i, 2:].tolist()) == targets[i]
    for i in range(64, 128):
        assert input_ids[i, 2:].tolist() == [180, 180, 180]

    # Beam reorder: [A, None] expanded/reordered to [A, A, None, None].
    p_a = [1, 2]
    p_b = [3, 4]
    proc_beam = GatedSpanLogitsProcessor([p_a, p_b], [(7, 8), None], vocab_size=16)
    reordered = torch.tensor([p_a + [7], p_a + [9], p_b + [1], p_b + [2]])
    b_scores = torch.zeros((4, 16))
    b_scores[:, 1] = 2.0
    out_beam = proc_beam(reordered, b_scores)
    assert int(out_beam[0].argmax().item()) == 8  # matching prefix steered
    assert int(out_beam[1].argmax().item()) == 1  # diverged prefix ignored
    assert int(out_beam[2].argmax().item()) == 1  # None untouched
    assert int(out_beam[3].argmax().item()) == 1  # None untouched
    assert proc_beam.stats()["diverged_rows"] == 1
