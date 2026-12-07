"""Hash-chained audit log and Jira dry-run anchors."""

from __future__ import annotations

import audit_store
from evidence_pack import pack_from_session, verify_evidence_pack


def test_hash_chain_valid_after_query_and_detects_tamper(isolated_store):
    session_id = audit_store.save_query_session(
        query="What is Uber's business model?",
        answer="Marketplace commission and driver supply.",
        session={"model": None, "validation": {"overall_grounding_score": 0.8}},
        reference_models=[{"title": "Business Model Canvas of Uber", "distance": 0.1}],
        grounding_score=0.8,
        hallucination_count=0,
    )
    audit_store.append_session_event(session_id, "canvas.saved", {"instruction": "Uber"})

    verified = audit_store.verify_audit_chain(session_id)
    assert verified["valid"] is True
    assert verified["event_count"] == 2
    assert verified["anchors"]["last_successful"]["sink"] == "jira"
    assert verified["anchors"]["last_successful"]["dry_run"] is True
    assert verified["anchors"]["missing_external_anchor"] is False

    events = audit_store.list_audit_events(session_id)
    audit_store.tamper_event_payload(session_id, events[0]["id"], {"query": "tampered"})
    broken = audit_store.verify_audit_chain(session_id)
    assert broken["valid"] is False
    assert broken["failed_event_id"] == events[0]["id"]


def test_evidence_pack_hash_covers_grounding_and_sources(isolated_store):
    session_id = audit_store.save_query_session(
        query="Create a BMC for an AI fitness coach",
        answer="Subscriptions and connected hardware.",
        session={},
        reference_models=[{"title": "Business Model Canvas of Peloton", "distance": 0.2}],
        grounding_score=0.85,
        hallucination_count=0,
    )
    record = audit_store.get_session(session_id)
    pack = pack_from_session(record)
    assert pack["session_id"] == session_id
    assert pack["grounding_score"] == 0.85
    assert pack["reference_models"][0]["title"].endswith("Peloton")
    assert verify_evidence_pack(pack) is True

    pack["grounding_score"] = 0.1
    assert verify_evidence_pack(pack) is False


def test_memory_store_mode(monkeypatch):
    monkeypatch.setenv("DATA_STORE", ":memory:")
    audit_store.close_store()
    try:
        assert audit_store.init_store() == "memory"
    finally:
        audit_store.close_store()


def test_unknown_session_is_rejected(isolated_store):
    assert audit_store.get_session("") is None
    assert audit_store.get_session("missing") is None
    try:
        audit_store.append_session_event("missing", "note", {})
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("append should reject an unknown session")


def test_anchor_dispatch_failure_does_not_drop_the_session(isolated_store, monkeypatch):
    def _boom(session_id):
        raise RuntimeError(f"sink down for {session_id}")

    monkeypatch.setattr("audit_anchor.dispatch_pending_anchors", _boom)
    session_id = audit_store.save_query_session(
        query="What is the canvas?",
        answer="Nine blocks.",
        session={},
        reference_models=[],
        grounding_score=0.5,
        hallucination_count=0,
    )
    assert audit_store.get_session(session_id)["query"].startswith("What")
