"""Tests for unique top-k retrieval (no duplicate reference models)."""

from langchain_core.documents import Document

from rag_service import dedupe_retrieval_results, similarity_search_unique


def _doc(title: str) -> Document:
    return Document(page_content=f"Business Model: {title}", metadata={"title": title})


def test_dedupe_keeps_best_score_per_title():
    results = [
        (_doc("Business Model Canvas of Uber"), 0.50),
        (_doc("Business Model Canvas of Uber"), 0.55),
        (_doc("Business Model Canvas of LinkedIn"), 0.60),
        (_doc("Business Model Canvas of Tesla"), 0.70),
    ]
    deduped = dedupe_retrieval_results(results, k=3)
    titles = [d.metadata["title"] for d, _ in deduped]

    assert len(deduped) == 3
    assert len(set(titles)) == 3
    assert titles[0] == "Business Model Canvas of Uber"
    assert deduped[0][1] == 0.50


def test_similarity_search_unique_with_mock_store():
    class MockIndex:
        ntotal = 6

    class MockStore:
        index = MockIndex()

        def similarity_search_with_score(self, query, k):
            pool = [
                (_doc("Business Model Canvas of Uber"), 0.40),
                (_doc("Business Model Canvas of Uber"), 0.41),
                (_doc("Business Model Canvas of Uber"), 0.42),
                (_doc("Business Model Canvas of Daimler car2go"), 0.55),
                (_doc("Business Model Canvas of Airbnb"), 0.60),
                (_doc("Business Model Canvas of Tesla"), 0.65),
            ]
            return pool[:k]

    out = similarity_search_unique(MockStore(), "bolt mobility", k=3)
    titles = [d.metadata["title"] for d, _ in out]

    assert len(out) == 3
    assert len(set(titles)) == 3
    assert titles[0] == "Business Model Canvas of Uber"
