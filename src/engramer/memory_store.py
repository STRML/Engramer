"""SQLite-backed hybrid (exact + CJK bigram FTS5 + dense cosine) memory store."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import sqlite3
import stat
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_MAX_QUERY_CHARS = 4096
_MAX_QUERY_TERMS = 64

_BAD_CHAR_RE = re.compile(r"[\x00\ud800-\udfff]")
_ASCII_DIGITS_RE = re.compile(r"(?<![0-9])[0-9]+(?![0-9])")

# CJK/Kana/Hangul characters excluding katakana middle dot U+30FB (a delimiter).
_CJK_CLASS = (
    r"\u3040-\u309f"
    r"\u30a0-\u30fa\u30fc-\u30ff"
    r"\u3130-\u318f"
    r"\u31f0-\u31ff"
    r"\u3400-\u4dbf"
    r"\u4e00-\u9fff"
    r"\uac00-\ud7af"
    r"\uf900-\ufaff"
    r"\U00020000-\U0002ebef"
    r"\U00030000-\U000323af"
)
_CJK_RUN_RE = re.compile(f"[{_CJK_CLASS}]+")
_SCRIPT_BOUNDARY_RE = re.compile(
    f"(?<=[{_CJK_CLASS}])(?=[^{_CJK_CLASS}])|(?<=[^{_CJK_CLASS}])(?=[{_CJK_CLASS}])"
)
_OUTER_DELIMS = ".,?!;:\"'()[]{}—–…\u3002\u3001\uff1f\uff01\u300c\u300d\u300e\u300f\uff08\uff09\u3010\u3011\u30fb"


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_token_ids(ids: Any) -> tuple[int, ...]:
    if isinstance(ids, (str, bytes)):
        raise ValueError("answer_token_ids must be a sequence of non-negative integers")
    out: list[int] = []
    for item in ids:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise ValueError("answer_token_ids elements must be integers (not bool)")
        val = int(item)
        if val < 0:
            raise ValueError("answer_token_ids elements must be non-negative")
        out.append(val)
    return tuple(out)


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _strip_bad_chars(text: str) -> str:
    return _BAD_CHAR_RE.sub("", text)


def _extract_tokens_and_grams(text: str) -> tuple[list[str], list[str]]:
    """Return deduplicated hex-encoded (exact_tokens, cjk_grams)."""
    cleaned = _strip_bad_chars(text)
    if not cleaned:
        return [], []
    norm = unicodedata.normalize("NFKC", cleaned).casefold()

    exact: list[str] = []
    exact_seen: set[str] = set()
    grams: list[str] = []
    gram_seen: set[str] = set()

    def add_exact(tok: str) -> None:
        if tok and tok not in exact_seen:
            exact_seen.add(tok)
            exact.append(f"t_{tok.encode('utf-8').hex()}")

    def add_gram(gram: str) -> None:
        if gram and gram not in gram_seen:
            gram_seen.add(gram)
            grams.append(f"g_{gram.encode('utf-8').hex()}")

    for ws_chunk in norm.split():
        for part in _SCRIPT_BOUNDARY_RE.split(ws_chunk):
            tok = part.strip(_OUTER_DELIMS)
            if not tok:
                continue
            add_exact(tok)
            if len(tok) > 2 and tok.endswith(("'s", "\u2019s")):
                stem = tok[:-2].rstrip(_OUTER_DELIMS)
                if stem:
                    add_exact(stem)
            for run in _CJK_RUN_RE.findall(tok):
                if len(run) >= 2:
                    for i in range(len(run) - 1):
                        add_gram(run[i : i + 2])

    for digits in _ASCII_DIGITS_RE.findall(norm):
        add_exact(digits)

    return exact, grams


def _build_fts_query(exact: list[str], grams: list[str]) -> str:
    """Build an explicit-OR FTS5 MATCH expression capped at _MAX_QUERY_TERMS."""
    terms: list[str] = []
    for tok in exact:
        if len(terms) >= _MAX_QUERY_TERMS:
            break
        terms.append(f"exact_tokens:{tok}")
    for gram in grams:
        if len(terms) >= _MAX_QUERY_TERMS:
            break
        terms.append(f"cjk_grams:{gram}")
    return " OR ".join(terms)


@dataclass(frozen=True)
class MemoryRecord:
    """A single versioned memory record with optional TTL and token cache."""

    record_id: str
    canonical_text: str
    answer_text: str
    answer_token_ids: tuple[int, ...] = ()
    vocab_hash: str | None = None
    source: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    ttl_s: float | None = None
    revision: int = 1
    deleted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("record_id must be a non-empty string")
        if not isinstance(self.canonical_text, str):
            raise ValueError("canonical_text must be a string")
        if not isinstance(self.answer_text, str):
            raise ValueError("answer_text must be a string")
        object.__setattr__(self, "answer_token_ids", _validate_token_ids(self.answer_token_ids))
        if self.vocab_hash is not None and not isinstance(self.vocab_hash, str):
            raise ValueError("vocab_hash must be a string or None")
        if not isinstance(self.source, str):
            raise ValueError("source must be a string")
        object.__setattr__(self, "created_at", _validate_finite_float(self.created_at, "created_at"))
        object.__setattr__(self, "updated_at", _validate_finite_float(self.updated_at, "updated_at"))
        if self.ttl_s is not None:
            ttl = _validate_finite_float(self.ttl_s, "ttl_s")
            if ttl <= 0.0:
                raise ValueError("ttl_s must be positive")
            object.__setattr__(self, "ttl_s", ttl)
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError("revision must be an integer >= 1")
        if not isinstance(self.deleted, bool):
            raise ValueError("deleted must be a bool")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")
        # Reject NaN/Infinity or non-JSON-serializable values eagerly.
        _strict_json_dumps(self.metadata)

    def is_expired(self, now: float) -> bool:
        """Return True when TTL is set and `now >= updated_at + ttl_s`."""
        ts = _validate_finite_float(now, "now")
        return self.ttl_s is not None and ts >= self.updated_at + self.ttl_s


@dataclass(frozen=True)
class SearchHit:
    """Hybrid search result with RRF score and optional component ranks."""

    record: MemoryRecord
    score: float
    lex_rank: int | None = None
    dense_rank: int | None = None


class MemoryStore:
    """Zero-daemon SQLite FTS5 + optional dense vector memory store."""

    def __init__(self, path: str | Path = ":memory:", *, dim: int | None = None) -> None:
        if dim is not None:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                raise ValueError("dim must be a positive integer or None")

        raw_path = os.fspath(path)
        self._is_memory = raw_path == ":memory:"

        if self._is_memory:
            self._conn = sqlite3.connect(":memory:")
            self.path: Path | None = None
        else:
            fd = os.open(raw_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fstat_res = os.fstat(fd)
                if not stat.S_ISREG(fstat_res.st_mode):
                    raise ValueError(f"memory store path is not a regular file: {raw_path}")
                lstat_res = os.lstat(raw_path)
                if lstat_res.st_ino != fstat_res.st_ino or lstat_res.st_dev != fstat_res.st_dev:
                    raise ValueError(f"memory store path changed during open: {raw_path}")
            finally:
                os.close(fd)
            resolved = Path(raw_path).resolve()
            self.path = resolved
            self._conn = sqlite3.connect(resolved.as_uri(), uri=True)

        try:
            self._conn.execute("PRAGMA trusted_schema=OFF")
            self._conn.execute("PRAGMA secure_delete=ON")
            self._init_schema(dim)
        except Exception:
            self._conn.close()
            raise

        self._dense_cache_version: int | None = None
        self._dense_cache: tuple[
            list[str],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ] | None = None

    def _init_schema(self, requested_dim: int | None) -> None:
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS meta ("
                "  key TEXT PRIMARY KEY,"
                "  value TEXT NOT NULL"
                ")"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS records ("
                "  record_id TEXT PRIMARY KEY,"
                "  canonical_text TEXT NOT NULL,"
                "  answer_text TEXT NOT NULL,"
                "  answer_token_ids TEXT NOT NULL,"
                "  vocab_hash TEXT,"
                "  source TEXT NOT NULL,"
                "  created_at REAL NOT NULL,"
                "  updated_at REAL NOT NULL,"
                "  ttl_s REAL,"
                "  revision INTEGER NOT NULL,"
                "  deleted INTEGER NOT NULL,"
                "  metadata TEXT NOT NULL,"
                "  embedding BLOB"
                ")"
            )
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5("
                "  record_id UNINDEXED,"
                "  exact_tokens,"
                "  cjk_grams,"
                "  tokenize=\"unicode61 tokenchars '_'\""
                ")"
            )

            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'store_id'"
            ).fetchone()
            if row is None:
                store_id = str(uuid.uuid4())
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('store_id', ?)", (store_id,)
                )
            else:
                store_id = row[0]
            self._store_id = store_id

            ver_row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'corpus_version'"
            ).fetchone()
            if ver_row is None:
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('corpus_version', '0')"
                )

            dim_row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'dim'"
            ).fetchone()
            if dim_row is None:
                stored_dim = requested_dim
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('dim', ?)",
                    ("" if stored_dim is None else str(stored_dim),),
                )
            else:
                stored_dim = int(dim_row[0]) if dim_row[0] else None
                if requested_dim is not None and stored_dim != requested_dim:
                    if stored_dim is None:
                        stored_dim = requested_dim
                        self._conn.execute(
                            "UPDATE meta SET value = ? WHERE key = 'dim'",
                            (str(stored_dim),),
                        )
                    else:
                        raise ValueError(
                            f"store dim mismatch: existing={stored_dim}, requested={requested_dim}"
                        )
            self.dim: int | None = stored_dim

    @property
    def store_id(self) -> str:
        return self._store_id

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _corpus_version(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key = 'corpus_version'"
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def _validate_embedding(self, vec: Any, name: str = "embedding") -> np.ndarray:
        if self.dim is None:
            raise ValueError(f"{name} provided but store dim is not configured")
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(f"{name} must be 1D with shape ({self.dim},)")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
        return arr.astype("<f4", copy=False)

    def _row_to_record(self, row: tuple[Any, ...]) -> MemoryRecord:
        (
            record_id,
            canonical_text,
            answer_text,
            answer_token_ids_json,
            vocab_hash,
            source,
            created_at,
            updated_at,
            ttl_s,
            revision,
            deleted,
            metadata_json,
        ) = row
        return MemoryRecord(
            record_id=record_id,
            canonical_text=canonical_text,
            answer_text=answer_text,
            answer_token_ids=tuple(json.loads(answer_token_ids_json)),
            vocab_hash=vocab_hash,
            source=source,
            created_at=float(created_at),
            updated_at=float(updated_at),
            ttl_s=None if ttl_s is None else float(ttl_s),
            revision=int(revision),
            deleted=bool(deleted),
            metadata=json.loads(metadata_json),
        )

    def put(
        self,
        record: MemoryRecord,
        *,
        embedding: Any | None = None,
        now: float | None = None,
    ) -> MemoryRecord:
        """Insert or update an active record, bumping revision and corpus_version."""
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.deleted:
            raise ValueError("use delete() to remove a record")

        emb_blob: bytes | None = None
        if embedding is not None:
            emb_blob = self._validate_embedding(embedding, "embedding").tobytes()

        with self._conn:
            existing = self._conn.execute(
                "SELECT revision, created_at FROM records WHERE record_id = ?",
                (record.record_id,),
            ).fetchone()
            if existing is not None:
                new_rev = int(existing[0]) + 1
                existing_created = float(existing[1])
            else:
                new_rev = record.revision
                existing_created = None

            if now is not None:
                ts = _validate_finite_float(now, "now")
                updated_at = ts
                created_at = existing_created if existing_created is not None else ts
            elif record.updated_at == 0.0:
                ts = time.time()
                updated_at = ts
                if existing_created is not None:
                    created_at = existing_created
                elif record.created_at != 0.0:
                    created_at = record.created_at
                else:
                    created_at = ts
            else:
                updated_at = record.updated_at
                if existing_created is not None:
                    created_at = existing_created
                elif record.created_at != 0.0:
                    created_at = record.created_at
                else:
                    created_at = updated_at

            token_ids_json = _strict_json_dumps(list(record.answer_token_ids))
            metadata_json = _strict_json_dumps(record.metadata)

            self._conn.execute(
                "INSERT INTO records ("
                "  record_id, canonical_text, answer_text, answer_token_ids, vocab_hash,"
                "  source, created_at, updated_at, ttl_s, revision, deleted, metadata, embedding"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?) "
                "ON CONFLICT(record_id) DO UPDATE SET "
                "  canonical_text=excluded.canonical_text,"
                "  answer_text=excluded.answer_text,"
                "  answer_token_ids=excluded.answer_token_ids,"
                "  vocab_hash=excluded.vocab_hash,"
                "  source=excluded.source,"
                "  created_at=excluded.created_at,"
                "  updated_at=excluded.updated_at,"
                "  ttl_s=excluded.ttl_s,"
                "  revision=excluded.revision,"
                "  deleted=0,"
                "  metadata=excluded.metadata,"
                "  embedding=excluded.embedding",
                (
                    record.record_id,
                    record.canonical_text,
                    record.answer_text,
                    token_ids_json,
                    record.vocab_hash,
                    record.source,
                    created_at,
                    updated_at,
                    record.ttl_s,
                    new_rev,
                    metadata_json,
                    emb_blob,
                ),
            )

            exact, grams = _extract_tokens_and_grams(record.canonical_text)
            self._conn.execute(
                "DELETE FROM records_fts WHERE record_id = ?", (record.record_id,)
            )
            self._conn.execute(
                "INSERT INTO records_fts (record_id, exact_tokens, cjk_grams) VALUES (?, ?, ?)",
                (record.record_id, " ".join(exact), " ".join(grams)),
            )
            self._conn.execute(
                "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) "
                "WHERE key = 'corpus_version'"
            )

        self._dense_cache_version = None
        self._dense_cache = None

        return MemoryRecord(
            record_id=record.record_id,
            canonical_text=record.canonical_text,
            answer_text=record.answer_text,
            answer_token_ids=record.answer_token_ids,
            vocab_hash=record.vocab_hash,
            source=record.source,
            created_at=created_at,
            updated_at=updated_at,
            ttl_s=record.ttl_s,
            revision=new_rev,
            deleted=False,
            metadata=dict(record.metadata),
        )

    def delete(self, record_id: str, *, now: float | None = None) -> bool:
        """Soft-delete a record, scrub all stored payloads, and remove from FTS5."""
        ts = time.time() if now is None else _validate_finite_float(now, "now")
        with self._conn:
            row = self._conn.execute(
                "SELECT deleted FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
            if row is None or bool(row[0]):
                return False
            self._conn.execute(
                "DELETE FROM records_fts WHERE record_id = ?", (record_id,)
            )
            self._conn.execute(
                "UPDATE records SET "
                "  canonical_text = '',"
                "  answer_text = '',"
                "  answer_token_ids = '[]',"
                "  vocab_hash = NULL,"
                "  source = '',"
                "  updated_at = ?,"
                "  ttl_s = NULL,"
                "  revision = revision + 1,"
                "  deleted = 1,"
                "  metadata = '{}',"
                "  embedding = NULL "
                "WHERE record_id = ?",
                (ts, record_id),
            )
            self._conn.execute(
                "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) "
                "WHERE key = 'corpus_version'"
            )

        self._dense_cache_version = None
        self._dense_cache = None
        return True

    def get(self, record_id: str, *, now: float | None = None) -> MemoryRecord | None:
        """Return an active, non-expired record or None."""
        read_now = time.time() if now is None else _validate_finite_float(now, "now")
        row = self._conn.execute(
            "SELECT record_id, canonical_text, answer_text, answer_token_ids, vocab_hash,"
            "       source, created_at, updated_at, ttl_s, revision, deleted, metadata "
            "FROM records WHERE record_id = ?",
            (record_id,),
        ).fetchone()
        if row is None:
            return None
        record = self._row_to_record(row)
        if record.deleted or record.is_expired(read_now):
            return None
        return record

    def corpus_digest(
        self,
        *,
        top_k: int | None = None,
        dense_enabled: bool | None = None,
    ) -> str:
        """Return SHA-256 digest binding store identity, active content, and retrieval config."""
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if dense_enabled is not None and not isinstance(dense_enabled, bool):
            raise ValueError("dense_enabled must be a bool or None")

        rows = self._conn.execute(
            "SELECT record_id, revision, canonical_text, answer_text, answer_token_ids, vocab_hash "
            "FROM records WHERE deleted = 0 ORDER BY record_id"
        ).fetchall()
        payload = {
            "v": 1,
            "store_id": self._store_id,
            "dim": self.dim,
            "records": [
                [r[0], int(r[1]), r[2], r[3], json.loads(r[4]), r[5]] for r in rows
            ],
            "top_k": top_k,
            "dense_enabled": dense_enabled,
        }
        return hashlib.sha256(_strict_json_dumps(payload).encode("utf-8")).hexdigest()

    def _load_dense_cache(self) -> tuple[
        list[str],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        version = self._corpus_version()
        if self._dense_cache is not None and self._dense_cache_version == version:
            return self._dense_cache

        assert self.dim is not None
        expected_bytes = 4 * self.dim
        rows = self._conn.execute(
            "SELECT record_id, updated_at, ttl_s, embedding "
            "FROM records WHERE deleted = 0 AND embedding IS NOT NULL ORDER BY record_id"
        ).fetchall()

        ids: list[str] = []
        updated_ats: list[float] = []
        has_ttl: list[bool] = []
        expires_at: list[float] = []
        vecs: list[np.ndarray] = []

        for rid, upd, ttl, blob in rows:
            if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
                raise ValueError(f"corrupt embedding length for record {rid!r}")
            vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"non-finite embedding stored for record {rid!r}")
            ids.append(rid)
            upd_f = float(upd)
            updated_ats.append(upd_f)
            if ttl is None:
                has_ttl.append(False)
                expires_at.append(math.inf)
            else:
                has_ttl.append(True)
                expires_at.append(upd_f + float(ttl))
            vecs.append(vec)

        if vecs:
            matrix = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            safe_norms = np.where(norms > 0.0, norms, 1.0)
            normed = np.where(norms > 0.0, matrix / safe_norms, 0.0)
        else:
            normed = np.zeros((0, self.dim), dtype=np.float32)

        cache = (
            ids,
            np.asarray(updated_ats, dtype=np.float64),
            np.asarray(has_ttl, dtype=bool),
            np.asarray(expires_at, dtype=np.float64),
            normed,
        )
        self._dense_cache_version = version
        self._dense_cache = cache
        return cache

    def search(
        self,
        query: str,
        *,
        query_vec: Any | None = None,
        top_k: int = 8,
        rrf_k: int = 60,
        now: float | None = None,
    ) -> list[SearchHit]:
        """Run TTL-filtered hybrid lexical (FTS5 BM25) + dense cosine search with RRF."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        read_now = time.time() if now is None else _validate_finite_float(now, "now")

        q_arr: np.ndarray | None = None
        if query_vec is not None:
            q_arr = self._validate_embedding(query_vec, "query_vec").astype(
                np.float32, copy=False
            )

        clean_query = _strip_bad_chars(query)[:_MAX_QUERY_CHARS]
        exact, grams = _extract_tokens_and_grams(clean_query)
        fts_query = _build_fts_query(exact, grams)

        if not fts_query and q_arr is None:
            return []

        pool_limit = max(top_k * 10, 64)
        lex_ranks: dict[str, int] = {}
        if fts_query:
            lex_rows = self._conn.execute(
                "SELECT r.record_id "
                "FROM records_fts f "
                "JOIN records r ON r.record_id = f.record_id "
                "WHERE records_fts MATCH ? "
                "  AND r.deleted = 0 "
                "  AND (r.ttl_s IS NULL OR r.updated_at + r.ttl_s > ?) "
                "ORDER BY bm25(records_fts) ASC, r.record_id ASC "
                "LIMIT ?",
                (fts_query, read_now, pool_limit),
            ).fetchall()
            for rank, (rid,) in enumerate(lex_rows, start=1):
                lex_ranks[rid] = rank

        dense_ranks: dict[str, int] = {}
        if q_arr is not None:
            q_norm = float(np.linalg.norm(q_arr))
            if q_norm > 0.0:
                q_unit = q_arr / q_norm
                ids, _updated_ats, has_ttl, expires_at, normed = self._load_dense_cache()
                if ids:
                    alive_mask = (~has_ttl) | (expires_at > read_now)
                    alive_indices = np.flatnonzero(alive_mask)
                    if alive_indices.size > 0:
                        sims = normed[alive_indices] @ q_unit
                        candidates = [
                            (float(sims[pos]), ids[int(alive_indices[pos])])
                            for pos in range(alive_indices.size)
                            if float(sims[pos]) > 0.0
                        ]
                        candidates.sort(key=lambda item: (-item[0], item[1]))
                        for rank, (_sim, rid) in enumerate(
                            candidates[:pool_limit], start=1
                        ):
                            dense_ranks[rid] = rank

        all_ids = set(lex_ranks) | set(dense_ranks)
        if not all_ids:
            return []

        scored: list[tuple[float, str, int | None, int | None]] = []
        for rid in all_ids:
            lr = lex_ranks.get(rid)
            dr = dense_ranks.get(rid)
            score = (1.0 / (rrf_k + lr) if lr is not None else 0.0) + (
                1.0 / (rrf_k + dr) if dr is not None else 0.0
            )
            scored.append((score, rid, lr, dr))
        scored.sort(key=lambda item: (-item[0], item[1]))
        top_items = scored[:top_k]

        placeholders = ",".join("?" for _ in top_items)
        fetched_rows = self._conn.execute(
            "SELECT record_id, canonical_text, answer_text, answer_token_ids, vocab_hash,"
            "       source, created_at, updated_at, ttl_s, revision, deleted, metadata "
            f"FROM records WHERE record_id IN ({placeholders})",
            [item[1] for item in top_items],
        ).fetchall()
        records_by_id = {row[0]: self._row_to_record(row) for row in fetched_rows}

        hits: list[SearchHit] = []
        for score, rid, lr, dr in top_items:
            rec = records_by_id.get(rid)
            if rec is None or rec.deleted or rec.is_expired(read_now):
                continue
            hits.append(SearchHit(record=rec, score=score, lex_rank=lr, dense_rank=dr))
        return hits
