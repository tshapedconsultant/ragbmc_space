"""
End-to-end tests against the FastAPI surface.

Uses a real query string and the real validation + JSONL save path.
LLM / embeddings / FAISS / web search are stubbed so CI needs no API keys.
"""

from __future__ import annotations

from langchain_core.documents import Document
from fastapi.testclient import TestClient

from api import create_app
from bmc_parser import load_bmc_json, parse_bmc_output, prepare_documents
from rag_service import RAGApplication, RAGService


PELOTON_OUTPUT = (
    "Customer Segments: Fitness enthusiasts [Model #1], home workout users [Model #1]; "
    "Value Propositions: Premium connected fitness equipment [Model #1], live and on-demand classes [Model #1]; "
    "Channels: Website [Model #1], retail showrooms [Model #1], mobile app [Model #1]; "
    "Customer Relationships: Community-driven [Model #1], instructor connections [Model #1]; "
    "Revenue Streams: Equipment sales [Model #1], monthly subscriptions [Model #1]; "
    "Key Resources: Connected hardware [Model #1], content library [Model #1], instructors [Model #1]; "
    "Key Activities: Hardware manufacturing [Model #1], content production [Model #1]; "
    "Key Partnerships: Equipment manufacturers [Model #1], music licensing [Model #1]; "
    "Cost Structure: Manufacturing [Model #1], content production [Model #1], technology [Model #1]"
)


class _LLMResult:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    def invoke(self, _messages):
        return _LLMResult(PELOTON_OUTPUT)


class _FakeLLMService:
    provider = "test"
    llm = _FakeLLM()
    embeddings = None


class _FakeIndex:
    ntotal = 1


class _FakeVectorStore:
    def __init__(self, document: Document):
        self.index = _FakeIndex()
        self._document = document

    def similarity_search_with_score(self, _query, k):
        return [(self._document, 0.12)][:k]


class _FakeVectorStoreService:
    def __init__(self, document: Document):
        self.vector_store = _FakeVectorStore(document)

    def is_ready(self) -> bool:
        return True

    def save(self) -> None:
        return None


def _peloton_document() -> Document:
    models = load_bmc_json()
    peloton = next(m for m in models if "Peloton" in m.get("instruction", ""))
    prepared = prepare_documents([peloton])[0]
    return Document(page_content=prepared["page_content"], metadata=prepared["metadata"])


def _build_rag_app(data_path: str) -> RAGApplication:
    models = [m for m in load_bmc_json() if "Generated Business Model" not in m.get("instruction", "")]
    rag_service = RAGService(
        llm_service=_FakeLLMService(),
        vector_store_service=_FakeVectorStoreService(_peloton_document()),
        bmc_models=models,
    )
    rag_app = RAGApplication(rag_service, data_path=data_path)
    rag_app.web_search_service = None
    rag_app._add_model_to_vector_store = lambda _data: True  # noqa: E731
    return rag_app


def test_e2e_search_grounding_and_canvas_dedupe(isolated_store, tmp_path):
    data_path = str(tmp_path / "models.jsonl")
    rag_app = _build_rag_app(data_path)
    client = TestClient(create_app(rag_app, mount_ui=False))

    query = "Create a BMC for an AI fitness coach"
    response = client.post("/search_and_answer", json={"query": query, "top_k": 3})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["query"] == query
    assert body["session_id"]
    assert body["grounding_score"] >= 0.6
    assert body["hallucination_count"] == 0
    assert body["is_reliable"] is True
    assert body["canvas"]
    assert "fitness" in body["answer"].lower() or "subscription" in body["answer"].lower()
    assert body["reference_models"]
    assert any("Peloton" in (ref.get("title") or "") for ref in body["reference_models"])

    session_id = body["session_id"]
    first = client.post(f"/save-canvas/{session_id}")
    assert first.status_code == 200, first.text
    assert first.json()["saved"] is True

    second = client.post(f"/save-canvas/{session_id}")
    assert second.status_code == 200, second.text
    assert second.json()["saved"] is False
    assert "already" in second.json()["message"].lower()

    pack = client.get(f"/export-evidence/{session_id}")
    assert pack.status_code == 200, pack.text
    evidence = pack.json()
    assert evidence["session_id"] == session_id
    assert evidence["query"] == query
    assert evidence["grounding_score"] >= 0.6
    assert evidence["hallucination_count"] == 0
    assert evidence["sha256"]
    assert evidence["timestamp"]
    assert evidence["reference_models"]

    audit = client.get(f"/audit/{session_id}")
    assert audit.status_code == 200
    chain = audit.json()
    assert chain["valid"] is True
    assert chain["event_count"] >= 3
    event_types = [event["event_type"] for event in chain["events"]]
    assert "query.answered" in event_types
    assert "canvas.saved" in event_types
    assert "canvas.duplicate_rejected" in event_types

    parsed = parse_bmc_output(PELOTON_OUTPUT)
    assert parsed["value_propositions"]
