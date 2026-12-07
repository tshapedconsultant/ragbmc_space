"""Isolated decisions in retrieval setup and the query gate.

No API keys, FAISS index, or live web search. The cases cover whether a
query may proceed, whether a company is already trusted, and whether a
canvas may be written.
"""

from __future__ import annotations

import pytest

import audit_store
from langchain_core.documents import Document

from api_config import APIConfigService
from rag_service import (
    LLMService,
    RAGApplication,
    RAGService,
    VectorStoreService,
    dedupe_retrieval_results,
    similarity_search_unique,
)


class _Service:
    def __init__(self, models=None, ready=True):
        self.llm = None
        self.llm_service = None
        self.embeddings = None
        self.provider = "stub"
        self.bmc_models = list(models or [])
        self.vector_store = None
        self.vector_store_service = None
        self.is_ready = ready
        self.api_provider = "stub"


class _Verification:
    def __init__(self, **kwargs):
        self.exists = kwargs.get("exists", False)
        self.inconclusive = kwargs.get("inconclusive", False)
        self.suggestions = kwargs.get("suggestions", [])
        self.input_name = kwargs.get("input_name", "Nexo")
        self.verified_name = kwargs.get("verified_name", "Nexo")
        self.industry_hints = kwargs.get("industry_hints", "")
        self.was_renamed = kwargs.get("was_renamed", False)


class _Web:
    def __init__(self, company, verification):
        self.company = company
        self.verification = verification
        self.verify_calls = 0

    def extract_company_name(self, _query):
        return self.company

    def verify_company(self, _name):
        self.verify_calls += 1
        return self.verification


def _doc(title: str, body: str = "model") -> Document:
    return Document(page_content=body, metadata={"title": title})


def test_llm_setup_fails_closed_without_keys(monkeypatch):
    with pytest.raises(ValueError, match="No API keys"):
        LLMService({})

    def unavailable(prefer_deepseek=True):
        raise RuntimeError(f"no credentials ({prefer_deepseek})")

    monkeypatch.setattr(APIConfigService, "get_api_config", staticmethod(unavailable))
    assert LLMService.create_with_fallback() is None


def test_vector_store_stays_empty_when_the_index_cannot_be_trusted(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Embeddings must be provided"):
        VectorStoreService(embeddings=None, documents=[], index_path=str(tmp_path / "missing"))

    def fail_load(*_args, **_kwargs):
        raise RuntimeError("corrupt index")

    monkeypatch.setattr("rag_service.FAISS.load_local", fail_load)
    index = tmp_path / "idx"
    index.mkdir()
    store = VectorStoreService(embeddings=object(), documents=[], index_path=str(index))
    assert store.is_ready() is False

    class Broken:
        def save_local(self, _path):
            raise OSError("disk full")

    store.vector_store = Broken()
    store.save()


def test_rag_service_refuses_to_start_without_a_corpus(monkeypatch):
    monkeypatch.setattr(
        LLMService,
        "create_with_fallback",
        classmethod(lambda cls, prefer_deepseek=True: None),
    )
    offline = RAGService(bmc_models=[])
    assert offline.is_ready is False
    assert offline.llm is None
    assert offline.embeddings is None
    assert offline.vector_store is None
    assert offline.api_provider == "No API"

    def missing_corpus():
        raise OSError("business-models-json.txt missing")

    monkeypatch.setattr("rag_service.load_bmc_json", missing_corpus)

    class Present:
        llm = None
        embeddings = object()
        provider = "stub"

    degraded = RAGService(llm_service=Present(), bmc_models=None)
    assert degraded.bmc_models == []
    assert degraded.vector_store_service is None
    assert degraded.is_ready is False


def test_retrieval_dedupe_drops_blank_and_non_positive_k():
    assert dedupe_retrieval_results([], 3) == []
    assert dedupe_retrieval_results([(_doc("Uber"), 0.2)], 0) == []
    blank = Document(page_content="", metadata={})
    kept = dedupe_retrieval_results([(blank, 0.1), (_doc("Uber"), 0.4), (_doc("Uber"), 0.2)], 2)
    assert [doc.metadata["title"] for doc, _score in kept] == ["Uber"]
    assert kept[0][1] == 0.2


def test_similarity_search_unique_handles_empty_and_short_first_pass():
    assert similarity_search_unique(None, "query", 3) == []

    class Empty:
        index = type("Index", (), {"ntotal": 0})()

    assert similarity_search_unique(Empty(), "query", 3) == []

    class ShortThenFull:
        def __init__(self):
            self.calls = []
            self.index = type("Index", (), {"ntotal": 4})()

        def similarity_search_with_score(self, _query, k):
            self.calls.append(k)
            if k < 4:
                return [(_doc("Uber"), 0.2), (_doc("Uber"), 0.3)]
            return [(_doc("Uber"), 0.2), (_doc("Bolt"), 0.4)]

    store = ShortThenFull()
    found = similarity_search_unique(store, "mobility", k=2, fetch_multiplier=1)
    assert store.calls == [2, 4]
    assert [doc.metadata["title"] for doc, _score in found] == ["Uber", "Bolt"]


def test_query_gate_refuses_blank_unready_and_unverified_companies(monkeypatch):
    app = RAGApplication(_Service(ready=True))
    text, _history, used_web, session = app.search_and_answer("   ", chat_history="prior")
    assert text == "Please enter a query."
    assert used_web is False
    assert session["model"] is None

    offline = RAGApplication(_Service(ready=False))
    text, _history, used_web, _session = offline.search_and_answer("Uber canvas")
    assert "not fully configured" in text
    assert used_web is False

    web = _Web("Nexo", _Verification(exists=False, suggestions=["Uber"]))
    refused = RAGApplication(_Service(ready=True, models=[{"instruction": "Business Model Canvas of Uber", "output": "x"}]))
    refused.web_search_service = web
    monkeypatch.setattr("rag_service.similarity_search_unique", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("retrieval")))
    text, _history, used_web, session = refused.search_and_answer("what is Nexo")
    assert "Company not verified" in text
    assert "*Uber*" in text
    assert used_web is False
    assert session["model"] is None
    assert web.verify_calls == 1


def test_known_company_skips_existence_check_and_empty_retrieval_stops(monkeypatch):
    models = [{"instruction": "Business Model Canvas of Uber", "output": "x"}]
    app = RAGApplication(_Service(ready=True, models=models))
    web = _Web("Uber", _Verification(exists=False))
    app.web_search_service = web
    monkeypatch.setattr("rag_service.similarity_search_unique", lambda *_a, **_k: [])
    text, _history, used_web, session = app.search_and_answer("Business Model Canvas of Uber")
    assert text == "No similar business models found. Try different keywords."
    assert used_web is False
    assert session["model"] is None
    assert web.verify_calls == 0
    assert app._is_company_in_database("uber") is True
    assert app._is_company_in_database("") is False
    assert app._is_company_in_database("Nexo") is False


def test_inconclusive_company_still_reaches_retrieval(monkeypatch):
    app = RAGApplication(_Service(ready=True, models=[]))
    app.web_search_service = _Web(
        "Nexo",
        _Verification(exists=False, inconclusive=True, verified_name="Nexo Ride", input_name="Nexo"),
    )
    seen = {}

    def capture(store, query, k):
        seen["query"] = query
        return []

    monkeypatch.setattr("rag_service.similarity_search_unique", capture)
    text, _history, _used, _session = app.search_and_answer("Nexo vtc mobility")
    assert "No similar business models" in text
    assert seen["query"].startswith("Business Model Canvas of Nexo Ride")
    assert "vtc" in seen["query"]
    assert "mobility" in seen["query"]


def test_retrieval_query_uses_company_and_typed_industry():
    app = RAGApplication(_Service())
    assert app._build_retrieval_query("plain question") == "plain question"
    enriched = app._build_retrieval_query("a vtc operator", company_name="Bolt")
    assert enriched.startswith("Business Model Canvas of Bolt")
    assert "vtc" in enriched
    hinted = app._build_retrieval_query("ignored", company_name="Bolt", industry_hints="ride-hailing")
    assert hinted.endswith("ride-hailing")
    assert app._industry_hints_from_query("") == ""


def test_search_error_returns_an_empty_session(monkeypatch):
    app = RAGApplication(_Service(ready=True))

    def broken(*_args, **_kwargs):
        raise RuntimeError("index offline")

    monkeypatch.setattr("rag_service.similarity_search_unique", broken)
    text, history, used_web, session = app.search_and_answer("canvas", chat_history="kept")
    assert text == "Error: index offline"
    assert history == "kept"
    assert used_web is False
    assert session["model"] is None


def test_duplicate_and_unindexed_models_are_not_persisted(isolated_store):
    models = [{"instruction": "Business Model Canvas of Uber", "output": "already"}]
    app = RAGApplication(_Service(ready=True, models=models), data_path=str(isolated_store / "models.txt"))
    session_id = audit_store.save_query_session(
        query="Uber",
        answer="existing",
        session={},
        reference_models=[],
        grounding_score=0.8,
        hallucination_count=0,
    )
    message, saved = app.validate_and_save_model(
        {"instruction": "Business Model Canvas of Uber", "output": "already"},
        session_id=session_id,
    )
    assert saved is False
    assert "already in the database" in message
    events = audit_store.list_audit_events(session_id)
    assert any(event["event_type"] == "canvas.duplicate_rejected" for event in events)

    assert app.save_model_to_json({}) is False
    message, saved = app.validate_and_save_model({})
    assert saved is False
    assert message.startswith("No model available")

    message, saved = app.validate_and_save_model(
        {"instruction": "Business Model Canvas of Nexo", "output": "Customer Segments: riders"},
        session_id=session_id,
    )
    assert saved is False
    assert message.startswith("Failed to save")
    failed = audit_store.list_audit_events(session_id)
    assert any(event["event_type"] == "canvas.save_failed" for event in failed)
    assert app.save_model_to_database({"instruction": "Business Model Canvas of Nexo", "output": "x"}) is False
