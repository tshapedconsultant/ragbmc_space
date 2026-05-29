"""Tests for pre-RAG company verification via web search."""

from unittest.mock import MagicMock, patch

import pytest

from web_search_service import WebSearchService, COMPANY_VERIFY_MIN_SCORE


@pytest.fixture
def web_service():
    return WebSearchService(llm=None)


def test_verify_company_accepts_known_name(web_service):
    mock_results = [
        {"title": "Deloitte - Wikipedia", "body": "Deloitte is a professional services network."},
        {"title": "Deloitte US | Services", "body": "Deloitte provides audit and consulting."},
    ]
    with patch.object(web_service.ddgs, "text", return_value=mock_results):
        result = web_service.verify_company("Deloitte")

    assert result.exists
    assert result.confidence >= COMPANY_VERIFY_MIN_SCORE
    assert result.verified_name == "Deloitte"


def test_verify_company_rejects_body_only_match(web_service):
    """Body-only mentions must not pass — title match required."""
    mock_results = [
        {
            "title": "Random article about startups",
            "body": "Xyzfakecorp is mentioned in this unrelated blog post.",
        },
    ]
    with patch.object(web_service.ddgs, "text", return_value=mock_results):
        result = web_service.verify_company("Xyzfakecorp")

    assert not result.exists


def test_verify_company_suggests_correction(web_service):
    mock_results = [
        {"title": "Deloitte - Wikipedia", "body": "Professional services firm."},
    ]
    with patch.object(web_service.ddgs, "text", return_value=mock_results):
        result = web_service.verify_company("Deloite")

    assert result.exists
    assert result.verified_name == "Deloitte"
    assert result.was_renamed


def test_verify_company_fail_closed_on_error(web_service):
    with patch.object(web_service.ddgs, "text", side_effect=RuntimeError("network down")):
        result = web_service.verify_company("Spotify")

    assert not result.exists
    assert result.inconclusive
    assert result.verified_name == "Spotify"


def test_verify_company_resolves_short_brand_from_seo_title(web_service):
    """'bolt' must not become a long Spanish marketing page title."""
    mock_results = [
        {
            "title": "Descubre los servicios de Bolt | Ride-hailing",
            "body": "Bolt is a mobility and ride-hailing platform with food delivery.",
        },
    ]
    with patch.object(web_service.ddgs, "text", return_value=mock_results):
        result = web_service.verify_company("bolt")

    assert result.exists
    assert result.verified_name == "Bolt"
    assert "ride" in result.industry_hints.lower() or "mobility" in result.industry_hints.lower()


def test_verify_company_lowercase_brand_uses_title_case_search(web_service):
    """Lowercase 'cabify' must verify via title-cased DDG queries."""
    cabify_results = [
        {
            "title": "La ciudad es tuya. Viaja con nosotros | Cabify",
            "body": "Cabify VTC movilidad transporte corporativo en España.",
        },
    ]

    def mock_text(query, max_results=8):
        if query.lower().startswith("cabify") and query != "cabify":
            return cabify_results
        if query in ('"cabify" company', "cabify company", "cabify company official"):
            return []
        if query == "Cabify":
            return cabify_results
        return []

    with patch.object(web_service.ddgs, "text", side_effect=mock_text):
        result = web_service.verify_company("cabify")

    assert result.exists
    assert result.verified_name == "Cabify"


def test_extract_company_name_supports_dotted_domains():
    ws = WebSearchService(llm=None)
    assert ws.extract_company_name("what is taxi.me business model?") == "taxi.me"
    assert ws.extract_company_name("What is Lyft business model?") == "Lyft"


def test_extract_company_name_strips_possessive():
    """Possessive 's must not leak into the company name (Uber's → Uber)."""
    ws = WebSearchService(llm=None)
    assert ws.extract_company_name("What is Uber's business model?") == "Uber"
    assert ws.extract_company_name("What is Netflix's business model?") == "Netflix"


def test_verify_company_accepts_official_domain(web_service):
    """Brand confirmed via official domain even when title is generic."""
    mock_results = [
        {
            "title": "Ride anytime",
            "body": "Get a ride in minutes.",
            "href": "https://www.lyft.com/rider",
        },
    ]
    with patch.object(web_service.ddgs, "text", return_value=mock_results):
        result = web_service.verify_company("lyft")

    assert result.exists
    assert result.verified_name == "Lyft"


def test_verify_company_inconclusive_when_no_web_results(web_service):
    with patch.object(web_service.ddgs, "text", return_value=[]):
        result = web_service.verify_company("cabify")

    assert not result.exists
    assert result.inconclusive
    assert result.verified_name == "Cabify"


def test_build_retrieval_query_enriches_company_queries():
    from rag_service import RAGApplication

    class _Stub:
        pass

    app = RAGApplication.__new__(RAGApplication)
    q = app._build_retrieval_query(
        "what is bolt business model",
        company_name="Bolt",
        industry_hints="ride-hailing mobility delivery",
    )
    assert "Business Model Canvas of Bolt" in q
    assert "ride-hailing" in q
