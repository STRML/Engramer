"""Tests for engramer.memory_store (v2 hybrid SQLite FTS5 + dense store)."""

from __future__ import annotations

import os
import stat

import numpy as np
import pytest

from engramer.memory_store import MemoryRecord, MemoryStore


def test_crud_persistence_and_file_safety(tmp_path):
    db_path = tmp_path / "mem.sqlite"
    with MemoryStore(db_path, dim=3) as store:
        mode = stat.S_IMODE(os.lstat(db_path).st_mode)
        assert mode == 0o600
        assert store._conn.execute("PRAGMA trusted_schema").fetchone()[0] == 0

        rec = MemoryRecord(
            record_id="r1",
            canonical_text="Badge label for office 015",
            answer_text="Cobalt Hawk",
            answer_token_ids=(10, 11),
            vocab_hash="vh1",
            source="handbook",
            metadata={"floor": 1},
        )
        saved = store.put(rec, embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32), now=100.0)
        assert saved.revision == 1
        assert saved.created_at == 100.0
        assert saved.updated_at == 100.0
        store_id = store.store_id

        updated = store.put(
            MemoryRecord(
                record_id="r1",
                canonical_text="Badge label for office 015",
                answer_text="Cobalt Wren",
                metadata={"floor": 2},
            ),
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            now=110.0,
        )
        assert updated.revision == 2
        assert updated.created_at == 100.0
        assert updated.updated_at == 110.0

    with MemoryStore(db_path, dim=3) as reopened:
        assert reopened.store_id == store_id
        got = reopened.get("r1", now=120.0)
        assert got is not None
        assert got.revision == 2
        assert got.answer_text == "Cobalt Wren"

    with pytest.raises(ValueError, match="dim mismatch"):
        MemoryStore(db_path, dim=4)


def test_symlink_rejected_before_resolve(tmp_path):
    target = tmp_path / "real.sqlite"
    target.write_bytes(b"")
    link = tmp_path / "link.sqlite"
    os.symlink(target, link)
    with pytest.raises(OSError):
        MemoryStore(link)

    dangling = tmp_path / "dangling.sqlite"
    os.symlink(tmp_path / "does_not_exist.sqlite", dangling)
    with pytest.raises(OSError):
        MemoryStore(dangling)


def test_soft_delete_scrubs_fts_and_payloads():
    with MemoryStore(":memory:", dim=2) as store:
        store.put(
            MemoryRecord(
                record_id="secret",
                canonical_text="top secret launch code alpha",
                answer_text="OMEGA-999",
                answer_token_ids=(1, 2, 3),
                vocab_hash="vh-secret",
                source="vault",
                metadata={"owner": "alice"},
            ),
            embedding=np.array([0.5, 0.5], dtype=np.float32),
            now=10.0,
        )
        assert store.delete("secret", now=20.0) is True
        assert store.delete("secret", now=21.0) is False
        assert store.get("secret", now=25.0) is None
        assert store.search("secret launch alpha", query_vec=np.array([0.5, 0.5]), now=25.0) == []

        row = store._conn.execute(
            "SELECT canonical_text, answer_text, answer_token_ids, vocab_hash, source, "
            "       metadata, embedding, deleted, revision, ttl_s "
            "FROM records WHERE record_id = 'secret'"
        ).fetchone()
        assert row == ("", "", "[]", None, "", "{}", None, 1, 2, None)
        fts_count = store._conn.execute(
            "SELECT COUNT(*) FROM records_fts WHERE record_id = 'secret'"
        ).fetchone()[0]
        assert fts_count == 0


def test_record_validation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        MemoryRecord(record_id="", canonical_text="a", answer_text="b")
    for bad_ttl in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            MemoryRecord(record_id="r", canonical_text="a", answer_text="b", ttl_s=bad_ttl)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MemoryRecord(record_id="r", canonical_text="a", answer_text="b", created_at=float("nan"))
    with pytest.raises(ValueError):
        MemoryRecord(record_id="r", canonical_text="a", answer_text="b", updated_at=float("inf"))
    with pytest.raises(ValueError):
        MemoryRecord(record_id="r", canonical_text="a", answer_text="b", metadata={"x": float("nan")})


def test_warm_dense_cache_ttl_expiry_zero_writes_no_starvation():
    with MemoryStore(":memory:", dim=2) as store:
        store.put(
            MemoryRecord("soon", "short lived fact", "short", ttl_s=10.0),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            now=100.0,
        )
        store.put(
            MemoryRecord("later", "long lived fact", "long", ttl_s=100.0),
            embedding=np.array([0.8, 0.6], dtype=np.float32),
            now=100.0,
        )
        q = np.array([1.0, 0.0], dtype=np.float32)

        # Warm the dense cache.
        hits_t0 = store.search("", query_vec=q, top_k=1, now=105.0)
        assert [h.record.record_id for h in hits_t0] == ["soon"]
        cached_ver = store._dense_cache_version
        assert cached_ver is not None

        # Advance past "soon"'s expiry with zero writes.
        hits_t1 = store.search("", query_vec=q, top_k=1, now=110.0)
        assert store._dense_cache_version == cached_ver
        assert [h.record.record_id for h in hits_t1] == ["later"]


def test_exact_token_digits_code_and_cjk_retrieval():
    with MemoryStore(":memory:") as store:
        store.put(MemoryRecord("d042", "office 042 badge", "amber"), now=1.0)
        store.put(MemoryRecord("d42", "office 42 badge", "green"), now=1.0)
        store.put(MemoryRecord("d015", "015号室のバッジのラベル", "teal"), now=1.0)
        store.put(MemoryRecord("cpp", "language C++ guide", "cpp-ans"), now=1.0)
        store.put(MemoryRecord("cs", "language C# guide", "cs-ans"), now=1.0)
        store.put(MemoryRecord("c", "language C guide", "c-ans"), now=1.0)
        store.put(MemoryRecord("u", "identifier foo_bar", "u-ans"), now=1.0)
        store.put(MemoryRecord("h", "identifier foo-bar", "h-ans"), now=1.0)
        store.put(MemoryRecord("col", "identifier foo::bar", "col-ans"), now=1.0)

        for q in ('042?', '042号室', 'オフィス042の', '"042"'):
            ids = [h.record.record_id for h in store.search(q, now=2.0)]
            assert "d042" in ids, f"expected d042 for query {q!r}, got {ids}"
            assert "d42" not in ids, f"unexpected d42 for query {q!r}, got {ids}"

        assert "d015" in [h.record.record_id for h in store.search("office 015?", now=2.0)]
        assert [h.record.record_id for h in store.search("015?", now=2.0)] == ["d015"]
        cjk_hits = [
            h.record.record_id
            for h in store.search("015号室のバッジのラベルは何ですか？", now=2.0)
        ]
        assert cjk_hits[0] == "d015"

        assert [h.record.record_id for h in store.search("C++", now=2.0)] == ["cpp"]
        assert [h.record.record_id for h in store.search("C#", now=2.0)] == ["cs"]
        assert [h.record.record_id for h in store.search("C", now=2.0)] == ["c"]

        assert [h.record.record_id for h in store.search("foo_bar", now=2.0)] == ["u"]
        assert [h.record.record_id for h in store.search("foo-bar", now=2.0)] == ["h"]
        assert [h.record.record_id for h in store.search("foo::bar", now=2.0)] == ["col"]


def test_query_sanitization_and_country_bucket():
    countries = [
        ("japan", "Tokyo"),
        ("france", "Paris"),
        ("germany", "Berlin"),
        ("italy", "Rome"),
        ("spain", "Madrid"),
        ("brazil", "Brasilia"),
        ("canada", "Ottawa"),
        ("india", "New Delhi"),
        ("kenya", "Nairobi"),
        ("egypt", "Cairo"),
    ]
    with MemoryStore(":memory:") as store:
        for country, capital in countries:
            store.put(MemoryRecord(country, f"capital of {country}", capital), now=1.0)

        hits = store.search("Japan?", now=2.0)
        assert hits and hits[0].record.record_id == "japan"

        # Adversarial / degenerate queries never raise syntax errors.
        assert store.search("", now=2.0) == []
        assert store.search("\x00\ud800", now=2.0) == []
        assert store.search('"unclosed (AND OR NOT *) : ^', now=2.0) == []
        assert store.search("\x00Japan?\ud800", now=2.0)[0].record.record_id == "japan"


def test_rrf_paraphrase_lift():
    with MemoryStore(":memory:", dim=2) as store:
        store.put(
            MemoryRecord("lex_only", "server rack power", "20A"),
            embedding=np.array([0.0, 1.0], dtype=np.float32),
            now=1.0,
        )
        store.put(
            MemoryRecord("both", "server rack cooling airflow", "rear exhaust"),
            embedding=np.array([0.9, 0.1], dtype=np.float32),
            now=1.0,
        )
        store.put(
            MemoryRecord("dense_only", "unrelated words", "something"),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            now=1.0,
        )
        hits = store.search(
            "server rack",
            query_vec=np.array([1.0, 0.0], dtype=np.float32),
            top_k=3,
            now=2.0,
        )
        assert hits[0].record.record_id == "both"
        assert hits[0].lex_rank is not None
        assert hits[0].dense_rank is not None


def test_corpus_digest_binds_identity_content_and_retrieval_params():
    with MemoryStore(":memory:", dim=2) as s1, MemoryStore(":memory:", dim=2) as s2:
        rec = MemoryRecord("r1", "fact A", "ans A", answer_token_ids=(1,), vocab_hash="vh1")
        s1.put(rec, now=1.0)
        s2.put(rec, now=1.0)
        # Two independent stores both at revision 1 must have distinct digests.
        assert s1.corpus_digest() != s2.corpus_digest()

        base = s1.corpus_digest(top_k=8, dense_enabled=False)
        assert s1.corpus_digest(top_k=4, dense_enabled=False) != base
        assert s1.corpus_digest(top_k=8, dense_enabled=True) != base

        # Mutating content directly simulates unbumped content tamper; digest catches it.
        s1._conn.execute("UPDATE records SET answer_text = 'tampered' WHERE record_id = 'r1'")
        assert s1.corpus_digest(top_k=8, dense_enabled=False) != base
