"""Build an integrity-checkable evidence pack (canonical JSON + SHA-256) for a session.

SHA-256 detects later edits of the canonical body. It is an integrity check,
not a digital signature. This module does not use a signing key.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def evidence_digest(body: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def build_evidence_pack(
    *,
    session_id: str,
    query: str,
    grounding_score: float,
    hallucination_count: int,
    reference_models: List[Any],
    timestamp: str,
) -> Dict[str, Any]:
    """
    Return the export payload. `sha256` covers every field except itself so
    a later edit of grounding_score / sources is detectable.
    """
    body = {
        "session_id": session_id,
        "query": query,
        "grounding_score": grounding_score,
        "hallucination_count": hallucination_count,
        "reference_models": reference_models,
        "timestamp": timestamp,
    }
    pack = dict(body)
    pack["sha256"] = evidence_digest(body)
    return pack


def pack_from_session(record: Dict[str, Any]) -> Dict[str, Any]:
    return build_evidence_pack(
        session_id=record["session_id"],
        query=record.get("query") or "",
        grounding_score=float(record.get("grounding_score") or 0.0),
        hallucination_count=int(record.get("hallucination_count") or 0),
        reference_models=list(record.get("reference_models") or []),
        timestamp=record.get("timestamp") or "",
    )


def verify_evidence_pack(pack: Dict[str, Any]) -> bool:
    """True when the embedded sha256 matches the canonical body."""
    provided = pack.get("sha256")
    if not provided:
        return False
    body = {key: value for key, value in pack.items() if key != "sha256"}
    expected = evidence_digest(body)
    return expected == provided


def session_not_found_payload(session_id: Optional[str]) -> Dict[str, Any]:
    return {"detail": "session_not_found", "session_id": session_id}
