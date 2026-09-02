"""Canonical evidence-pack hashing."""

from evidence_pack import build_evidence_pack, evidence_digest, verify_evidence_pack


def test_sha256_is_canonical_and_excludes_itself():
    pack = build_evidence_pack(
        session_id="abc",
        query="What is Netflix's business model?",
        grounding_score=0.85,
        hallucination_count=0,
        reference_models=[{"title": "Netflix", "distance": 0.11}],
        timestamp="2026-05-29T10:13:29Z",
    )
    expected = {
        "session_id": "abc",
        "query": "What is Netflix's business model?",
        "grounding_score": 0.85,
        "hallucination_count": 0,
        "reference_models": [{"title": "Netflix", "distance": 0.11}],
        "timestamp": "2026-05-29T10:13:29Z",
    }
    assert pack["sha256"] == evidence_digest(expected)
    assert verify_evidence_pack(pack) is True
    pack["query"] = "changed"
    assert verify_evidence_pack(pack) is False
