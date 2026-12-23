"""Escaped prompt injection helpers for active retrieved memory records."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence

from .memory_store import MemoryRecord

_BAD_CHARS_RE = re.compile(r"[\x00\u202a-\u202e\u2066-\u2069]")
_INST_TAG_RE = re.compile(r"\[/?inst\]", re.IGNORECASE)
_RETRIEVED_TAG_RE = re.compile(r"</?retrieved_facts\b", re.IGNORECASE)


def _strip_control_and_bidi(text: str) -> str:
    return _BAD_CHARS_RE.sub("", text)


def _neutralize_inst(text: str) -> str:
    cur = text
    while True:
        nxt = _INST_TAG_RE.sub("", cur)
        if nxt == cur:
            return cur
        cur = nxt


def _sanitize_field(text: str) -> str:
    return _neutralize_inst(_strip_control_and_bidi(text))


def _sanitize_user_text(text: str) -> str:
    cur = _neutralize_inst(_strip_control_and_bidi(text))
    cur = cur.replace("<|", "\\u003c|").replace("|>", "|\\u003e")
    cur = _RETRIEVED_TAG_RE.sub(lambda m: "\\u003c" + m.group(0)[1:], cur)
    return cur


def _active_records(records: Sequence[MemoryRecord], now: float | None) -> list[MemoryRecord]:
    read_now = time.time() if now is None else now
    return [r for r in records if not r.deleted and not r.is_expired(read_now)]


def _encode_record_line(record: MemoryRecord) -> str:
    obj: dict[str, str] = {
        "id": _sanitize_field(record.record_id),
        "fact": _sanitize_field(record.canonical_text),
        "answer": _sanitize_field(record.answer_text),
    }
    if record.source:
        obj["source"] = _sanitize_field(record.source)
    line = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        line.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def format_session_core(
    records: Sequence[MemoryRecord],
    *,
    now: float | None = None,
) -> str:
    """Format active records deterministically as escaped JSON lines inside <retrieved_facts>."""
    active = _active_records(records, now)
    if not active:
        return ""
    active.sort(key=lambda r: r.record_id)
    lines = [_encode_record_line(r) for r in active]
    return "<retrieved_facts>\n" + "\n".join(lines) + "\n</retrieved_facts>"


def format_turn_suffix(
    user_text: str,
    records: Sequence[MemoryRecord],
    *,
    now: float | None = None,
) -> str:
    """Prepend active retrieved facts to user_text, or return user_text unchanged when empty."""
    active = _active_records(records, now)
    if not active:
        return user_text
    block = format_session_core(active, now=now)
    safe_user = _sanitize_user_text(user_text)
    return f"{block}\n\n{safe_user}"
