"""Offline tests for selective semantic retrieval and its generation boundary."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from engramer import (
    ConfidenceGate,
    EngramAdapter,
    Scope,
    SemanticGate,
    SemanticIndex,
    SSDMemory,
)


@pytest.fixture
def tok():
    words = "[PAD] [UNK] badge color pass room 007 008 date rent is amber red pale blue lab"
    vocab = {w: i for i, w in enumerate(words.split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", padding_side="left"
    )


def encode(texts):
    """A deliberately imperfect encoder that confuses attributes of a badge."""

    def embed(t):
        for word, vec in (
            ("rent", [0, 0, 1]),
            ("date", [0, 1, 0]),
            ("case", [0.8, 0, 0.6]),
            ("pass", [0.8, 0.6, 0]),
            ("ambiguous", [1, 1, 0]),
        ):
            if word in t.split():
                return vec
        return [1, 0, 0]

    return np.array([embed(t) for t in texts], dtype=np.float32)


encode.fingerprint = "offline-test-encoder"
SCOPE = Scope(
    entity=("BADGE", "pass", "バッジ"),
    relation=("color", "色"),
    namespace=("room", "号室"),
    exclude=("lab", "rent", "研究室"),
)


def test_features_and_non_overridable_veto(tok):
    idx = SemanticIndex.fit(
        ["badge color room 007"], tok, encoder=encode, scopes=[SCOPE], negatives=["case 007"]
    )
    gate = SemanticGate(np.zeros(SemanticGate.size), threshold=0.1)  # Accept every candidate.
    probes = [
        "not the badge color room 007",
        "００７号室のバッジの色ではなく",
        "LAB badge 007",
        "００７研究室のバッジの色",
        "case 007",
        "badge 007 008",
        "badge 7",
        "007",
        "current badge 007",  # 'rent' is just a substring here.
    ]
    candidates = idx.candidates(probes)
    for owner, values in candidates[:2]:
        assert owner == 0
        f = dict(zip(SemanticGate.fields, values, strict=True))
        for key in ("entity", "relation", "namespace", "negation", "has_negative"):
            assert f[key] == 1
        assert f["negative_cosine"] == pytest.approx(0.8)
        assert f["negative_gap"] == pytest.approx(0.2)
    assert candidates[2:-1] == [(None, None)] * 6
    assert idx.match_many(probes, gate=gate) == [0, 0, None, None, None, None, None, None, 0]
    with pytest.raises(TypeError):
        idx.match("badge 007", gate=ConfidenceGate(np.zeros(5)))


def test_same_id_other_owner_and_tied_scores(tok):
    idx = SemanticIndex.fit(
        ["badge color room 007", "badge date room 007"],
        tok,
        encoder=encode,
        aliases={0: ["color badge 007"]},
    )
    assert idx.match_many(["007 badge", "badge date 007", "ambiguous 007"]) == [0, 1, None]
    assert idx.match("pass 007", margin=0.1) == 0
    assert idx.match("pass 007", margin=0.3) is None
    assert idx.match("pass 007", threshold=0.9) is None
    assert idx.match("date 0007") is None
    assert idx.match("date ００７") == 1


def test_numeric_masked_alias_projection_is_not_reweighted_by_ids(tok):
    prompts = ["badge room 007 is", "badge room 008 is"]
    variants = {0: ["pass 007"], 1: ["pass 008"]}
    one = SemanticIndex.fit(prompts[:1], tok, encoder=encode, aliases={0: variants[0]})
    two = SemanticIndex.fit(prompts, tok, encoder=encode, aliases=variants)
    assert not np.allclose(one.projection.matrix, np.eye(3))
    np.testing.assert_array_equal(one.projection.matrix, two.projection.matrix)
    assert two.match_many(["pass 007", "pass 008", "pass 8", "pass"]) == [0, 1, None, None]
    with pytest.raises(ValueError, match="numeric"):
        SemanticIndex.fit(prompts, tok, encoder=encode, projection_pairs=[("pass 8", 1)])


@pytest.mark.parametrize("k", [0, 1])
def test_mining_is_per_bucket_and_retains_explicit_negatives(tok, k):
    idx = SemanticIndex.fit(
        ["badge 007", "badge 008"],
        tok,
        encoder=encode,
        negatives=["rent 007"],
        negative_pool=["rent 007", "date 007", "case 007", "case 007", "pass 008", "case 009"],
        hard_k=k,
    )
    negatives = [
        (key, form)
        for key, form, owner in zip(idx.keys, idx.forms, idx.owners, strict=True)
        if owner < 0
    ]
    expected = [(("007",), "rent")]
    if k:
        expected.extend([(("007",), "case"), (("008",), "pass")])
    assert sorted(negatives) == sorted(expected)
    assert idx.match("case 007") == (None if k else 0)
    assert idx.match("pass 008") == (None if k else 1)
    assert idx.match("case 009") is None


def test_non_numeric_owner_abstains_on_tied_negative(tok):
    idx = SemanticIndex.fit(
        ["badge color", "rent"], tok, encoder=encode, negatives=["another badge"]
    )
    assert idx.match_many(["badge", "rent", "rent 007", ""]) == [None, 1, None, None]
    assert idx.match_many([]) == []
    assert Scope().features("unseen") == (0.5, 0.5, 0.5)


def test_gate_fit_calibration_and_roundtrip(tok, tmp_path):
    idx = SemanticIndex.fit(
        ["badge color room 007"],
        tok,
        encoder=encode,
        scopes=[SCOPE],
        aliases={0: ["pass color 007"]},
        negatives=["rent room 007"],
    )
    train = [
        "tell the badge color room 007",
        "007号室のバッジの色",
        "not the badge room 007",
        "007号室のバッジ以外",
    ]
    gate = SemanticGate.fit(idx, train, [0, 0, None, None])
    cal = ["color of badge room 007", "instead of badge room 007", "lab 007"]
    gate2 = gate.calibrated(idx, cal, [0, None, None], max_fpr=0)
    assert gate.threshold == 0.5
    assert idx.match_many(cal, gate=gate2) == [0, None, None]
    idx.save_pretrained(tmp_path)
    gate2.save_pretrained(tmp_path)
    loaded = SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=encode)
    reloaded = SemanticGate.from_pretrained(tmp_path)
    assert loaded.scopes == idx.scopes
    assert reloaded.threshold == gate2.threshold
    np.testing.assert_array_equal(idx.projection.matrix, loaded.projection.matrix)
    probes = ["room 007 badge color please", "room 007 without badge", "lab 007", "badge 7"]
    assert loaded.match_many(probes, gate=reloaded) == [0, None, None, None]
    with pytest.raises(ValueError, match="encoder"):
        SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=lambda t: encode(t))
    tok.add_tokens(["new_word"])
    with pytest.raises(ValueError, match="vocabulary"):
        SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=encode)


def test_calibration_groups_ties_and_counts_hard_misses(tok):
    idx = SemanticIndex.fit(["badge 007"], tok, encoder=encode)
    gate = SemanticGate(np.zeros(SemanticGate.size))
    queries = ["card 007", "unrelated 007", "badge 7"]
    labels = [0, None, None]
    strict = gate.calibrated(idx, queries, labels, max_fpr=0.49)
    permissive = gate.calibrated(idx, queries, labels, max_fpr=0.5)
    assert idx.match_many(queries, gate=strict) == [None, None, None]
    assert idx.match_many(queries, gate=permissive) == [0, 0, None]
    with pytest.raises(ValueError):
        gate.calibrated(idx, queries, labels, max_fpr=-0.1)
    with pytest.raises(ValueError):
        gate.calibrated(idx, queries, [None] * len(queries))
    with pytest.raises(ValueError):
        SemanticGate.fit(idx, ["badge 007", "badge 008"], [0, None])


@pytest.mark.parametrize("disk", [False, True])
def test_multitoken_semantic_generation_and_rejected_colliding_prompt(tok, tmp_path, disk):
    prompts = ["badge room 007 is", "badge room 008 is"]
    idx = SemanticIndex.fit(
        prompts,
        tok,
        encoder=encode,
        aliases={0: ["pass 007"], 1: ["pass 008"]},
        scopes=[SCOPE] * 2,
    )
    answers = tok(["pale red", "pale blue"], add_special_tokens=False).input_ids
    memory = EngramAdapter.fit(
        [row + answer for row, answer in zip(idx.token_ids, answers)], vocab_size=len(tok)
    )
    batch = tok(["pass 008", "pass 007", "lab room 007 is"], padding=True, return_tensors="pt")
    assert memory.lookup(batch.input_ids[-1])  # Would fire if suffix fallback leaked through.
    gate = SemanticGate(np.zeros(SemanticGate.size), threshold=0.2)

    def generate(adapter):
        proc = idx.logits_processor(
            adapter, batch.input_ids, tokenizer=tok, gate=gate, answer_ids=answers
        )
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(tok),
                n_positions=10,
                n_embd=8,
                n_head=1,
                n_layer=1,
                initializer_range=0.0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=None,
                bos_token_id=None,
            )
        ).eval()
        base = model.generate(**batch, max_new_tokens=2)
        out = model.generate(**batch, max_new_tokens=2, logits_processor=[proc])
        assert out[:2, -2:].tolist() == [answers[1], answers[0]]
        assert torch.equal(out[2], base[2])

    if disk:
        memory.save_ssd_pretrained(tmp_path)
        with SSDMemory.from_pretrained(tmp_path, tokenizer=tok) as db:
            generate(db)
    else:
        generate(memory)


def test_veto_generator_cannot_silently_disappear():
    with pytest.raises(ValueError):
        Scope(exclude=(term for term in ["lab", "forbidden"]))


def test_reject_corrupt_owner_key(tmp_path, tok):
    idx = SemanticIndex.fit(["badge 007"], tok, encoder=encode, aliases={0: ["pass 007"]})
    idx.keys[1] = ("008",)
    idx.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="inconsistent numeric"):
        SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=encode)


def test_scope_focus_and_penalty(tok, tmp_path):
    schema = Scope(
        entity=["badge", "バッジ"],
        relation=["color", "色"],
        conflicts=["door", "ドア"],
        mismatch_penalty=0.2,
    )
    idx = SemanticIndex.fit(
        ["badge color 007"], tok, encoder=encode, scopes=[schema], negatives=["door color 007"]
    )
    # Identical dense vectors can be distinguished by the supplied schema.
    assert idx.match("badge color 007") == 0
    assert idx.match("door color 007") is None
    assert idx.match("badge color 007, not door color") == 0
    assert idx.match("007 ドアではなくバッジの色") == 0
    assert idx.match("007 バッジではなくドアの色") is None
    idx.save_pretrained(tmp_path)
    reload = SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=encode)
    assert reload.match("badge color 007") == 0
    with pytest.raises(ValueError):
        Scope(mismatch_penalty=float("nan"))


def test_preserve_canonical_never_overrides_ambiguity_or_veto(tok):
    gate = SemanticGate(np.zeros(SemanticGate.size), threshold=0.999)
    idx = SemanticIndex.fit(["badge 007"], tok, encoder=encode, preserve_canonical=True)
    assert idx.match("BADGE ００７", gate=gate) == 0
    assert idx.match("007 badge", gate=gate) is None
    for kwargs in [{"scopes": [Scope(exclude=["badge"])]}, {"negatives": ["badge 007"]}]:
        veto = SemanticIndex.fit(
            ["badge 007"], tok, encoder=encode, preserve_canonical=True, **kwargs
        )
        assert veto.match("badge 007", gate=gate) is None
    with pytest.raises(ValueError, match="no feasible"):
        gate.calibrated(idx, ["badge 007", "badge 007 please"], [None, 0], max_fpr=0)


def test_balanced_threshold_keeps_tied_predictions_together(tok):
    idx = SemanticIndex.fit(["badge 007"], tok, encoder=encode)
    gate = SemanticGate(np.zeros(SemanticGate.size))
    queries = ["badge 007", "pass 007", "rent 008", "card 007"]
    result = gate.calibrated(idx, queries, [0, 0, None, None], max_fpr=None)
    assert idx.match_many(queries, gate=result) == [0, 0, None, 0]
