"""
SQLite session store with a hash-chained audit log.

Each query / canvas save / evidence export appends an event whose hash
covers (session_id, event_type, timestamp, payload, previous_hash).
Tampering with a past row breaks verify_audit_chain().

External WORM/attestation is optional via audit_anchor sinks (Jira/Rekor/S3).
The local chain is tamper-evident, not tamper-proof.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None
_store_mode: str = "memory"


@dataclass(frozen=True)
class AuditAppend:
    event_id: int
    seq: int
    root_hash: str
    prev_root: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _event_hash(
    session_id: str,
    event_type: str,
    timestamp: str,
    payload_json: str,
    previous_hash: str,
) -> str:
    envelope = _canonical_json(
        {
            "session_id": session_id,
            "event_type": event_type,
            "timestamp": timestamp,
            "payload": json.loads(payload_json),
            "previous_hash": previous_hash,
        }
    )
    return hashlib.sha256(envelope.encode("utf-8")).hexdigest()


def _init_locked() -> str:
    global _conn, _store_mode
    if _conn is not None:
        return _store_mode
    path = settings.data_store()
    if path == ":memory:":
        _conn = sqlite3.connect(":memory:", check_same_thread=False, timeout=5.0)
        _store_mode = "memory"
    else:
        parent = Path(path).parent
        if parent and str(parent) not in {".", ""}:
            parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
        _store_mode = "sqlite"
        _conn.execute("PRAGMA journal_mode=WAL")
    _conn.execute("PRAGMA foreign_keys=ON")
    _conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "session_id TEXT PRIMARY KEY NOT NULL, "
        "query TEXT NOT NULL, "
        "answer TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, "
        "created_at TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )
    _conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_events ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT NOT NULL, "
        "event_type TEXT NOT NULL, "
        "timestamp TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, "
        "previous_hash TEXT NOT NULL, "
        "event_hash TEXT NOT NULL UNIQUE, "
        "FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE)"
    )
    _conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_events_session "
        "ON audit_events(session_id, id)"
    )
    _conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_heads ("
        "session_id TEXT PRIMARY KEY NOT NULL, "
        "event_count INTEGER NOT NULL, "
        "head_hash TEXT NOT NULL, "
        "FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE)"
    )
    _conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_anchors ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT NOT NULL, "
        "seq INTEGER NOT NULL, "
        "event_id INTEGER NOT NULL, "
        "root_hash TEXT NOT NULL, "
        "prev_root TEXT NOT NULL, "
        "created_at TEXT NOT NULL, "
        "sink TEXT NOT NULL, "
        "external_ref TEXT, "
        "verification_json TEXT NOT NULL DEFAULT '{}', "
        "status TEXT NOT NULL, "
        "FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE)"
    )
    _conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_anchors_session "
        "ON audit_anchors(session_id, seq, id)"
    )
    _conn.commit()
    return _store_mode


def init_store() -> str:
    with _lock:
        return _init_locked()


def close_store() -> None:
    global _conn, _store_mode
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None
            _store_mode = "memory"


def store_mode() -> str:
    with _lock:
        return _store_mode


def _append_audit_event_locked(
    session_id: str,
    event_type: str,
    payload: Dict[str, Any],
) -> AuditAppend:
    assert _conn is not None
    head = _conn.execute(
        "SELECT event_count, head_hash FROM audit_heads WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    previous_hash = head[1] if head else ""
    seq = (head[0] + 1) if head else 1
    timestamp = utc_now_iso()
    payload_json = _canonical_json(payload)
    current_hash = _event_hash(session_id, event_type, timestamp, payload_json, previous_hash)
    cursor = _conn.execute(
        "INSERT INTO audit_events"
        "(session_id, event_type, timestamp, payload_json, previous_hash, event_hash) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, event_type, timestamp, payload_json, previous_hash, current_hash),
    )
    _conn.execute(
        "INSERT INTO audit_heads(session_id, event_count, head_hash) VALUES (?, 1, ?) "
        "ON CONFLICT(session_id) DO UPDATE SET "
        "event_count=audit_heads.event_count + 1, head_hash=excluded.head_hash",
        (session_id, current_hash),
    )
    return AuditAppend(
        event_id=int(cursor.lastrowid),
        seq=seq,
        root_hash=current_hash,
        prev_root=previous_hash,
    )


def _insert_pending_anchors_locked(session_id: str, append: AuditAppend) -> None:
    assert _conn is not None
    from audit_anchor import sinks_for_pending_rows

    created_at = utc_now_iso()
    for sink in sinks_for_pending_rows():
        _conn.execute(
            "INSERT INTO audit_anchors"
            "(session_id, seq, event_id, root_hash, prev_root, created_at, sink, "
            "external_ref, verification_json, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, '{}', 'pending')",
            (
                session_id,
                append.seq,
                append.event_id,
                append.root_hash,
                append.prev_root,
                created_at,
                sink,
            ),
        )


def _dispatch_anchors(session_id: str) -> None:
    try:
        from audit_anchor import dispatch_pending_anchors

        dispatch_pending_anchors(session_id)
    except Exception:
        logger.exception("audit anchor dispatch failed session=%s", session_id)


def save_query_session(
    *,
    query: str,
    answer: str,
    session: Dict[str, Any],
    reference_models: List[Dict[str, Any]],
    grounding_score: float,
    hallucination_count: int,
    session_id: Optional[str] = None,
) -> str:
    """Persist a query result and append a hash-chained audit event."""
    sid = session_id or str(uuid.uuid4())
    timestamp = utc_now_iso()
    record = {
        "session_id": sid,
        "query": query,
        "answer": answer,
        "session": session,
        "reference_models": reference_models,
        "grounding_score": grounding_score,
        "hallucination_count": hallucination_count,
        "timestamp": timestamp,
    }
    audit_payload = {
        "query": query,
        "grounding_score": grounding_score,
        "hallucination_count": hallucination_count,
        "reference_models": [m.get("title") for m in reference_models],
        "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
    }
    with _lock:
        _init_locked()
        assert _conn is not None
        with _conn:
            _conn.execute(
                "INSERT INTO sessions"
                "(session_id, query, answer, payload_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "query=excluded.query, answer=excluded.answer, "
                "payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (sid, query, answer, _canonical_json(record), timestamp, timestamp),
            )
            append = _append_audit_event_locked(sid, "query.answered", audit_payload)
            _insert_pending_anchors_locked(sid, append)
    _dispatch_anchors(sid)
    logger.info(
        "session saved id=%s grounding=%.2f hallucinations=%d store=%s",
        sid,
        grounding_score,
        hallucination_count,
        store_mode(),
    )
    return sid


def append_session_event(
    session_id: str,
    event_type: str,
    payload: Dict[str, Any],
) -> AuditAppend:
    with _lock:
        _init_locked()
        assert _conn is not None
        row = _conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"No session for session_id={session_id}")
        with _conn:
            append = _append_audit_event_locked(session_id, event_type, payload)
            _insert_pending_anchors_locked(session_id, append)
    _dispatch_anchors(session_id)
    return append


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    if not session_id:
        return None
    with _lock:
        _init_locked()
        assert _conn is not None
        row = _conn.execute(
            "SELECT payload_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])


def list_audit_events(session_id: str) -> List[dict]:
    with _lock:
        _init_locked()
        assert _conn is not None
        rows = _conn.execute(
            "SELECT id, event_type, timestamp, payload_json, previous_hash, event_hash "
            "FROM audit_events WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "session_id": session_id,
            "event_type": row[1],
            "timestamp": row[2],
            "payload": json.loads(row[3]),
            "previous_hash": row[4],
            "event_hash": row[5],
        }
        for row in rows
    ]


def list_audit_anchors(session_id: str) -> List[dict]:
    with _lock:
        _init_locked()
        assert _conn is not None
        rows = _conn.execute(
            "SELECT id, seq, event_id, root_hash, prev_root, created_at, sink, "
            "external_ref, verification_json, status "
            "FROM audit_anchors WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [_anchor_row(session_id, row) for row in rows]


def list_pending_anchors(session_id: str) -> List[dict]:
    with _lock:
        _init_locked()
        assert _conn is not None
        rows = _conn.execute(
            "SELECT id, seq, event_id, root_hash, prev_root, created_at, sink, "
            "external_ref, verification_json, status "
            "FROM audit_anchors WHERE session_id = ? AND status = 'pending' ORDER BY id",
            (session_id,),
        ).fetchall()
    return [_anchor_row(session_id, row) for row in rows]


def update_anchor(
    anchor_id: int,
    *,
    status: str,
    external_ref: Optional[str],
    verification: dict,
) -> None:
    with _lock:
        _init_locked()
        assert _conn is not None
        _conn.execute(
            "UPDATE audit_anchors SET status = ?, external_ref = ?, verification_json = ? "
            "WHERE id = ?",
            (status, external_ref, _canonical_json(verification), anchor_id),
        )
        _conn.commit()


def _anchor_row(session_id: str, row) -> dict:
    try:
        verification = json.loads(row[8] or "{}")
    except json.JSONDecodeError:
        verification = {}
    return {
        "id": row[0],
        "session_id": session_id,
        "seq": row[1],
        "event_id": row[2],
        "root_hash": row[3],
        "prev_root": row[4],
        "created_at": row[5],
        "sink": row[6],
        "external_ref": row[7],
        "verification": verification,
        "status": row[9],
    }


def _anchors_summary(head_hash: str, anchors: List[dict]) -> dict:
    from audit_anchor import sinks_for_pending_rows

    configured = settings.audit_anchor_sinks()
    active = sinks_for_pending_rows()
    successful = [row for row in anchors if row["status"] == "anchored"]
    last_successful = successful[-1] if successful else None
    head_matches = None
    if last_successful and head_hash:
        head_matches = secrets.compare_digest(last_successful["root_hash"], head_hash)
    missing = bool(active) and not (
        head_hash
        and any(
            row["status"] == "anchored"
            and secrets.compare_digest(row["root_hash"], head_hash)
            for row in anchors
        )
    )
    last_public = None
    if last_successful:
        verification = last_successful.get("verification") or {}
        last_public = {
            "sink": last_successful["sink"],
            "seq": last_successful["seq"],
            "root_hash": last_successful["root_hash"],
            "external_ref": last_successful["external_ref"],
            "status": last_successful["status"],
            "created_at": last_successful["created_at"],
            "dry_run": bool(verification.get("dry_run")),
        }
    return {
        "configured_sinks": configured,
        "active_sinks": active,
        "last_successful": last_public,
        "head_matches_last_anchor": head_matches,
        "missing_external_anchor": missing,
    }


def verify_audit_chain(session_id: str) -> dict:
    """Verify the local chain and whether the head matches a successful external anchor."""
    with _lock:
        _init_locked()
        assert _conn is not None
        rows = _conn.execute(
            "SELECT id, event_type, timestamp, payload_json, previous_hash, event_hash "
            "FROM audit_events WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        head = _conn.execute(
            "SELECT event_count, head_hash FROM audit_heads WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        anchor_rows = _conn.execute(
            "SELECT id, seq, event_id, root_hash, prev_root, created_at, sink, "
            "external_ref, verification_json, status "
            "FROM audit_anchors WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    anchors = [_anchor_row(session_id, row) for row in anchor_rows]
    previous_hash = ""
    failed_event_id = None
    valid_links = True
    for row in rows:
        event_id, event_type, timestamp, payload_json, stored_previous, stored_hash = row
        try:
            expected_hash = _event_hash(
                session_id, event_type, timestamp, payload_json, previous_hash
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            valid_links = False
            failed_event_id = event_id
            break
        if stored_previous != previous_hash or not secrets.compare_digest(
            stored_hash, expected_hash
        ):
            valid_links = False
            failed_event_id = event_id
            break
        previous_hash = stored_hash
    checkpoint_valid = bool(
        valid_links
        and head
        and head[0] == len(rows)
        and secrets.compare_digest(head[1], previous_hash)
    )
    if valid_links and not checkpoint_valid:
        failed_event_id = rows[-1][0] if rows else None
    return {
        "valid": checkpoint_valid,
        "event_count": len(rows),
        "head_hash": previous_hash,
        "failed_event_id": failed_event_id if not checkpoint_valid else None,
        "anchors": _anchors_summary(previous_hash, anchors),
        "events": [
            {
                "id": row[0],
                "event_type": row[1],
                "timestamp": row[2],
                "event_hash": row[5],
            }
            for row in rows
        ],
    }


def tamper_event_payload(session_id: str, event_id: int, payload: dict) -> None:
    """Test helper: rewrite a stored payload without updating the hash."""
    with _lock:
        _init_locked()
        assert _conn is not None
        _conn.execute(
            "UPDATE audit_events SET payload_json = ? WHERE session_id = ? AND id = ?",
            (_canonical_json(payload), session_id, event_id),
        )
        _conn.commit()


def clear() -> None:
    with _lock:
        _init_locked()
        assert _conn is not None
        _conn.execute("DELETE FROM audit_anchors")
        _conn.execute("DELETE FROM audit_events")
        _conn.execute("DELETE FROM audit_heads")
        _conn.execute("DELETE FROM sessions")
        _conn.commit()
