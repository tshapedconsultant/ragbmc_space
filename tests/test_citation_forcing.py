"""Citation-forcing: prompt rules, context model_id, validator opt-in checks."""

from bmc_parser import extract_bmc_blocks_from_response, parse_bmc_output
from bmc_validator import format_bmc_with_validation, strip_validation_markers, validate_bmc_output
from prompt_config import GROUNDING_INSTRUCTION


CONTEXT = (
    "Business Model: Stripe\n"
    "Value Propositions: Online payment processing, Developer-friendly APIs\n"
    "Revenue Streams: Transaction fees, Subscription for Stripe Atlas\n"
)


def test_grounding_instruction_merges_citation_rules_without_dropping_old_ones():
    text = GROUNDING_INSTRUCTION
    assert "[Model #X]" in text
    assert "[NO_CITATION]" in text
    assert "[INFERRED]" in text
    assert "SAME BMC block" in text
    assert "NEVER invent specific numbers" in text
    assert "innovative solutions" in text


def test_valid_citation_with_overlapping_context_is_grounded():
    blocks = {"value_propositions": ["Online payment processing [Model #1]"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert report.hallucination_count == 0
    assert len(report.blocks["value_propositions"].grounded_items) == 1
    assert report.blocks["value_propositions"].grounded_items[0][0] == "Online payment processing"


def test_missing_citation_is_no_citation_hallucination():
    blocks = {"value_propositions": ["Online payment processing"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert report.hallucination_count == 1
    tagged = report.blocks["value_propositions"].hallucinated_items[0]
    assert tagged.startswith("[NO_CITATION]")
    assert "Online payment processing" in tagged
    assert all("[NO SOURCE]" not in h for h in report.blocks["value_propositions"].hallucinated_items)


def test_inferred_without_citation_is_also_no_citation():
    blocks = {"channels": ["[INFERRED] Night-time demand"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert report.hallucination_count == 1
    assert report.blocks["channels"].hallucinated_items[0].startswith("[NO_CITATION]")


def test_inferred_with_valid_citation_is_not_no_citation():
    blocks = {"value_propositions": ["[INFERRED] Developer-friendly APIs [Model #1]"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert all("[NO_CITATION]" not in h for h in report.blocks["value_propositions"].hallucinated_items)
    assert report.hallucination_count == 0


def test_out_of_range_citation_is_invalid():
    blocks = {"value_propositions": ["Online payment processing [Model #99]"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert report.hallucination_count == 1
    tagged = report.blocks["value_propositions"].hallucinated_items[0]
    assert tagged.startswith("[INVALID_CITATION]")
    assert "[NO_CITATION]" not in tagged
    assert "[NO SOURCE]" not in tagged


def test_require_citations_false_keeps_plain_items_valid():
    blocks = {"value_propositions": ["Online payment processing"]}
    report = validate_bmc_output(blocks, retrieved_context=CONTEXT)
    assert report.hallucination_count == 0
    assert len(report.blocks["value_propositions"].grounded_items) == 1


def test_citation_does_not_skip_filler_detection():
    blocks = {"value_propositions": ["innovative solutions [Model #1]"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
        confidence_scorer=lambda item: 0.99,
    )
    assert report.hallucination_count == 1
    assert report.blocks["value_propositions"].hallucinated_items[0].startswith("[GENERIC]")


def test_missing_citation_does_not_double_count_no_source():
    blocks = {"value_propositions": ["Quantum blockchain metaverse"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    assert report.total_items == 1
    assert report.hallucination_count == 1
    assert report.blocks["value_propositions"].hallucinated_items == [
        "[NO_CITATION] Quantum blockchain metaverse"
    ]


def test_canvas_strips_citations_and_no_citation_tags():
    blocks = {
        "value_propositions": [
            "Online payment processing [Model #1]",
            "Quantum blockchain [Model #1]",
        ]
    }
    report = validate_bmc_output(
        blocks,
        retrieved_context=CONTEXT,
        require_citations=True,
        reference_model_count=2,
    )
    formatted = format_bmc_with_validation(blocks, report)
    text = formatted["value_propositions"]
    assert "[Model #" not in text
    assert "[NO_CITATION]" not in text
    assert "✅ Online payment processing" in text
    assert "⚠️ Quantum blockchain" in text


def test_extract_default_strips_citations_preserve_keeps_them():
    markdown = """
## Value Propositions
- Online payment processing [Model #1]
- [INFERRED] Night-time demand [Model #2]
"""
    stripped = extract_bmc_blocks_from_response(markdown)
    assert stripped["value_propositions"][0] == "Online payment processing"
    assert "Night-time demand" in stripped["value_propositions"]
    assert all("[Model #" not in item for item in stripped["value_propositions"])

    kept = extract_bmc_blocks_from_response(markdown, preserve_citations=True)
    assert "Online payment processing [Model #1]" in kept["value_propositions"]
    assert any("[Model #2]" in item for item in kept["value_propositions"])


def test_semicolon_parse_preserve_citations():
    raw = (
        "Value Propositions: Online payment processing [Model #1], Developer APIs [Model #2]; "
        "Revenue Streams: Transaction fees [Model #1]"
    )
    default = parse_bmc_output(raw)
    assert default["value_propositions"][0] == "Online payment processing"
    preserved = parse_bmc_output(raw, preserve_citations=True)
    assert preserved["value_propositions"][0] == "Online payment processing [Model #1]"
    assert preserved["value_propositions"][1] == "Developer APIs [Model #2]"


def test_strip_validation_markers_removes_citation_suffix():
    assert strip_validation_markers("✅ Online payments [Model #1]") == "Online payments"
    assert strip_validation_markers("[NO_CITATION] Fake item") == "Fake item"
    assert strip_validation_markers("[INVALID_CITATION] Bad cite") == "Bad cite"
