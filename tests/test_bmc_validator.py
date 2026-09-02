"""Tests for BMC hallucination validation layer."""

import pytest

from bmc_validator import (
    BMCValidationReport,
    BlockValidation,
    FABRICATED_NUMBER_RE,
    GENERIC_FILLER,
    GROUNDED_THRESHOLD,
    INFERRED_THRESHOLD,
    _compute_grounding_confidence,
    empty_session_state,
    format_bmc_with_validation,
    format_validation_banner,
    strip_validation_markers,
    validate_bmc_output,
    validation_report_from_session,
    validation_report_to_session,
)


CONTEXT = (
    "Business Model: Stripe\n"
    "Value Propositions: Online payment processing, Developer-friendly APIs\n"
    "Revenue Streams: Transaction fees, Subscription for Stripe Atlas\n"
    "Customer Segments: Online businesses, Marketplaces\n"
)


@pytest.mark.parametrize(
    "item,expect_hallucinated",
    [
        ("Online payment processing", False),
        ("Transaction fees", False),
        ("innovative solutions", True),
        ("$500M market share in 50+ countries", True),
        ("Quantum blockchain metaverse platform", True),
    ],
)
def test_validate_item_grounding(item, expect_hallucinated):
    blocks = {"value_propositions": [item, "Not available", "Not available"]}
    report = validate_bmc_output(blocks, retrieved_context=CONTEXT)

    block = report.blocks["value_propositions"]
    if expect_hallucinated:
        assert len(block.hallucinated_items) >= 1
    else:
        assert len(block.grounded_items) >= 1


def test_overall_grounding_score():
    blocks = {
        "value_propositions": ["Online payment processing", "innovative solutions", "Transaction fees"],
        "revenue_streams": ["Not available", "Not available", "Not available"],
    }
    report = validate_bmc_output(blocks, retrieved_context=CONTEXT)

    assert report.total_items == 3
    assert report.hallucination_count == 1
    assert 0.5 <= report.overall_grounding_score <= 0.7
    assert not report.is_reliable


def test_format_bmc_with_validation_marks_items():
    blocks = {
        "value_propositions": ["Online payment processing", "innovative solutions"],
    }
    report = validate_bmc_output(blocks, retrieved_context=CONTEXT)
    formatted = format_bmc_with_validation(blocks, report)

    assert "✅ Online payment processing" in formatted["value_propositions"]
    assert "⚠️ innovative solutions" in formatted["value_propositions"]


def test_validation_banner_warns_on_hallucinations():
    blocks = {"value_propositions": ["innovative solutions"]}
    report = validate_bmc_output(blocks, retrieved_context=CONTEXT)
    banner = format_validation_banner(report)

    assert "⚠️" in banner
    assert "Grounding check" in banner


def test_strip_validation_markers():
    assert strip_validation_markers("✅ Online payments") == "Online payments"
    assert strip_validation_markers("[NO SOURCE] Fake item") == "Fake item"
    assert strip_validation_markers("⚠️ innovative solutions") == "innovative solutions"
    assert strip_validation_markers("🌐 Subscription billing") == "Subscription billing"


def test_web_reverify_rescues_no_source_items():
    """Items without context overlap should pass after verify_claim confirms them."""
    blocks = {
        "revenue_streams": ["Subscription billing platform", "Not available", "Not available"],
    }

    def mock_verify(claim: str, company: str):
        if "subscription billing" in claim.lower():
            return True, 0.75
        return False, 0.0

    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        web_verifier=mock_verify,
        company_name="Acme Corp",
    )

    block = report.blocks["revenue_streams"]
    assert report.web_verified_count == 1
    assert report.hallucination_count == 0
    assert len(block.web_verified_items) == 1
    assert block.web_verified_items[0][0] == "Subscription billing platform"


def test_web_reverify_shown_in_canvas():
    blocks = {"value_propositions": ["Cloud-native analytics", "Not available", "Not available"]}

    def mock_verify(claim: str, company: str):
        return True, 0.8

    report = validate_bmc_output(
        blocks,
        retrieved_context="",
        web_verifier=mock_verify,
        company_name="Datadog",
    )
    formatted = format_bmc_with_validation(blocks, report)
    assert "🌐 Cloud-native analytics" in formatted["value_propositions"]


def test_validation_banner_mentions_web_verified():
    blocks = {"channels": ["Mobile app store", "Not available", "Not available"]}

    def mock_verify(claim: str, company: str):
        return True, 0.6

    report = validate_bmc_output(
        blocks,
        retrieved_context="",
        web_verifier=mock_verify,
        company_name="Spotify",
    )
    banner = format_validation_banner(report)
    assert "web search" in banner.lower()
    assert report.web_verified_count == 1


def test_injected_semantic_scorer_overrides_keyword_overlap():
    """
    Sin scorer, "Monthly recurring billing" no aparece literalmente en CONTEXT
    (keyword overlap bajo). Con un scorer semántico mock que devuelve 0.85,
    debe ser grounded.
    """
    blocks = {"revenue_streams": ["Monthly recurring billing"]}

    high_confidence_scorer = lambda item: 0.85

    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        confidence_scorer=high_confidence_scorer,
    )
    block = report.blocks["revenue_streams"]
    assert len(block.grounded_items) == 1
    assert block.grounded_items[0][1] == 0.85
    assert report.hallucination_count == 0


def test_filler_caught_even_with_high_semantic_score():
    """
    Filler genérico debe marcarse como [GENERIC] aunque el scorer semántico
    le dé alta confianza — la lista de filler es señal fuerte de invención.
    """
    blocks = {"value_propositions": ["innovative solutions"]}

    misleading_scorer = lambda item: 0.95

    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        confidence_scorer=misleading_scorer,
    )
    block = report.blocks["value_propositions"]
    assert len(block.hallucinated_items) == 1
    assert "[GENERIC]" in block.hallucinated_items[0]


def test_fabricated_numbers_caught_even_with_high_semantic_score():
    blocks = {"customer_segments": ["$500M annual contracts"]}

    misleading_scorer = lambda item: 0.9

    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        confidence_scorer=misleading_scorer,
    )
    block = report.blocks["customer_segments"]
    assert len(block.hallucinated_items) == 1
    assert "[UNVERIFIED NUMBER]" in block.hallucinated_items[0]


def test_semantic_scorer_below_inferred_threshold_marks_no_source():
    blocks = {"channels": ["Fully invented channel"]}

    low_scorer = lambda item: 0.2

    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        confidence_scorer=low_scorer,
    )
    block = report.blocks["channels"]
    assert len(block.hallucinated_items) == 1
    assert "[NO SOURCE]" in block.hallucinated_items[0]


# ---------------------------------------------------------------------------
# Generic filler detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filler", sorted(GENERIC_FILLER))
def test_every_generic_filler_phrase_is_flagged(filler):
    """Each curated filler phrase must be caught regardless of semantic score."""
    report = validate_bmc_output(
        {"value_propositions": [filler]},
        retrieved_context=CONTEXT,
        confidence_scorer=lambda item: 0.99,  # even with max confidence
    )
    block = report.blocks["value_propositions"]
    assert len(block.hallucinated_items) == 1
    assert block.hallucinated_items[0].startswith("[GENERIC]")
    assert report.hallucination_count == 1


def test_generic_filler_detection_is_case_insensitive():
    report = validate_bmc_output(
        {"value_propositions": ["INNOVATIVE Solutions"]},
        retrieved_context=CONTEXT,
        confidence_scorer=lambda item: 0.9,
    )
    block = report.blocks["value_propositions"]
    assert "[GENERIC]" in block.hallucinated_items[0]


def test_non_filler_specific_item_is_not_flagged_as_generic():
    report = validate_bmc_output(
        {"value_propositions": ["Marketplace commission per ride"]},
        retrieved_context=CONTEXT,
        confidence_scorer=lambda item: 0.9,
    )
    block = report.blocks["value_propositions"]
    assert all("[GENERIC]" not in h for h in block.hallucinated_items)


def test_filler_phrase_inside_item_increments_hallucination_count():
    """Substring match on GENERIC_FILLER still tags [GENERIC] (no new marker)."""
    report = validate_bmc_output(
        {"value_propositions": ["Deliver innovative solutions for SMBs"]},
        retrieved_context=CONTEXT,
        confidence_scorer=lambda item: 0.99,
    )
    block = report.blocks["value_propositions"]
    assert report.hallucination_count == 1
    assert len(block.hallucinated_items) == 1
    assert block.hallucinated_items[0].startswith("[GENERIC]")


# ---------------------------------------------------------------------------
# Fabricated number detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "item",
    [
        "$500M revenue",
        "$10B valuation",
        "$5K monthly",
        "25% market share",
        "10 million users",
        "50+ countries",
        "operating in 120 countries",
    ],
)
def test_fabricated_numbers_match(item):
    assert FABRICATED_NUMBER_RE.search(item) is not None


@pytest.mark.parametrize(
    "item",
    [
        "Marketplace commission (~20%)",          # percentage, but not "market share"
        "Transaction fees",
        "Subscription billing",
        "Mobile apps for iOS and Android",
        "Two-sided marketplace",
    ],
)
def test_legitimate_items_have_no_fabricated_numbers(item):
    assert FABRICATED_NUMBER_RE.search(item) is None


def test_fabricated_number_item_is_flagged_over_high_confidence():
    report = validate_bmc_output(
        {"revenue_streams": ["$2B annual recurring revenue"]},
        retrieved_context=CONTEXT,
        confidence_scorer=lambda item: 0.95,
    )
    block = report.blocks["revenue_streams"]
    assert len(block.hallucinated_items) == 1
    assert block.hallucinated_items[0].startswith("[UNVERIFIED NUMBER]")


# ---------------------------------------------------------------------------
# Grounding confidence calculation (keyword overlap fallback)
# ---------------------------------------------------------------------------

def test_grounding_confidence_full_overlap():
    ctx = "online payment processing and developer apis"
    assert _compute_grounding_confidence("Online payment processing", ctx) == 1.0


def test_grounding_confidence_zero_overlap():
    ctx = "online payment processing"
    assert _compute_grounding_confidence("Quantum blockchain metaverse", ctx) == 0.0


def test_grounding_confidence_partial_overlap():
    ctx = "online payment processing"
    # words: online, payment, quantum -> 2 of 3 present
    score = _compute_grounding_confidence("Online payment quantum", ctx)
    assert score == pytest.approx(2 / 3, abs=1e-6)


def test_grounding_confidence_ignores_stopwords_and_short_words():
    # Only stopwords / <3-char tokens -> no scorable words -> 0.0
    assert _compute_grounding_confidence("the a of in on", "anything here") == 0.0


def test_grounding_confidence_empty_item():
    assert _compute_grounding_confidence("", "some context") == 0.0


def test_grounding_confidence_is_case_insensitive():
    assert _compute_grounding_confidence("TRANSACTION FEES", "transaction fees apply") == 1.0


# ---------------------------------------------------------------------------
# strip_validation_markers — edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("✅ Online payments", "Online payments"),
        ("⚠️ innovative solutions", "innovative solutions"),
        ("🔶 Driver network", "Driver network"),
        ("❓ Unknown item", "Unknown item"),
        ("🌐 Subscription billing", "Subscription billing"),
        ("[NO SOURCE] Fake item", "Fake item"),
        ("[GENERIC] filler", "filler"),
        ("[UNVERIFIED NUMBER] $5B", "$5B"),
        ("[INFERRED] Guessed item", "Guessed item"),
        ("[WEB VERIFIED] Real item", "Real item"),
        ("[DB] From database", "From database"),
        ("[WEB] From web", "From web"),
        ("NOT VERIFIED - shaky claim", "shaky claim"),
        ("[NO_CITATION] Missing cite", "Missing cite"),
        ("[INVALID_CITATION] Bad id", "Bad id"),
        ("Online payments [Model #1]", "Online payments"),
        ("[INFERRED] Night-time demand [Model #2]", "Night-time demand"),
        ("Plain item with no markers", "Plain item with no markers"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_strip_validation_markers_single(raw, expected):
    assert strip_validation_markers(raw) == expected


def test_strip_validation_markers_stacked_emoji_and_bracket():
    # Multiple stacked markers should all be removed
    assert strip_validation_markers("✅ [INFERRED] Driver network") == "Driver network"
    assert strip_validation_markers("⚠️ [NO SOURCE] Fake") == "Fake"


def test_strip_validation_markers_also_cleans_markdown_and_rationale():
    # Delegates trailing cleanup to clean_bmc_item_display
    assert strip_validation_markers("✅ **Bold label**") == "Bold label"
    assert strip_validation_markers("🔶 Commission — adapted from Uber") == "Commission"


def test_strip_validation_markers_idempotent():
    once = strip_validation_markers("✅ [INFERRED] Mobile app")
    twice = strip_validation_markers(once)
    assert once == twice == "Mobile app"


# ---------------------------------------------------------------------------
# Session-state serialization round-trip
# ---------------------------------------------------------------------------

def _build_report() -> BMCValidationReport:
    blocks = {
        "value_propositions": ["Online payment processing", "innovative solutions"],
        "revenue_streams": ["Transaction fees"],
    }
    return validate_bmc_output(blocks, retrieved_context=CONTEXT)


def test_session_serialization_round_trip_preserves_scalars():
    report = _build_report()
    data = validation_report_to_session(report)
    restored = validation_report_from_session(data)

    assert restored is not None
    assert restored.total_items == report.total_items
    assert restored.hallucination_count == report.hallucination_count
    assert restored.web_verified_count == report.web_verified_count
    assert restored.overall_grounding_score == pytest.approx(report.overall_grounding_score)


def test_session_serialization_round_trip_preserves_blocks():
    report = _build_report()
    restored = validation_report_from_session(validation_report_to_session(report))

    assert set(restored.blocks.keys()) == set(report.blocks.keys())
    vp = restored.blocks["value_propositions"]
    assert isinstance(vp, BlockValidation)
    # grounded_items must come back as (text, float) tuples
    assert all(isinstance(t, tuple) and len(t) == 2 for t in vp.grounded_items)


def test_session_serialization_empty_report_returns_none():
    empty_report = BMCValidationReport()  # total_items == 0
    assert validation_report_to_session(empty_report) is None


def test_session_deserialization_handles_none_and_empty():
    assert validation_report_from_session(None) is None
    assert validation_report_from_session({}) is None
    assert validation_report_from_session({"total_items": 0}) is None


def test_empty_session_state_shape():
    state = empty_session_state()
    assert state == {
        "session_id": None,
        "model": None,
        "is_prediction": False,
        "validation": None,
        "company_name": None,
    }


# ---------------------------------------------------------------------------
# Threshold sanity
# ---------------------------------------------------------------------------

def test_thresholds_ordered_and_in_range():
    assert 0.0 < INFERRED_THRESHOLD < GROUNDED_THRESHOLD < 1.0
