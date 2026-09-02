"""Constraint-based generation + shared GENERIC_FILLER prompt constraints."""

import json

from langchain_core.documents import Document

from bmc_validator import GENERIC_FILLER
from prompt_config import (
    AVAILABLE_ITEMS_HEADING,
    GROUNDING_INSTRUCTION,
    format_available_items,
    format_banned_phrases,
    generation_query_prompt,
    information_query_prompt,
)
from rag_service import RAGApplication


def _doc(title: str, blocks: dict) -> Document:
    return Document(
        page_content=f"Business Model: {title}",
        metadata={"title": title, "full_data": blocks},
    )


FIXTURE_ITEM = "Marketplace commission"


def test_format_available_items_includes_retrieved_excludes_placeholders_caps_at_15():
    items = {
        "value_propositions": [
            FIXTURE_ITEM,
            "Not available",
            "n/a",
            "no data",
            "insufficient data",
        ]
        + [f"Extra item {i}" for i in range(20)]
    }
    md = format_available_items(items)

    assert AVAILABLE_ITEMS_HEADING in md
    assert FIXTURE_ITEM in md
    assert "Value Propositions" in md
    assert "Not available" not in md
    assert "insufficient data" not in md.lower()
    # Heading must not be confused with a leftover n/a placeholder line
    assert "- n/a" not in md.lower()

    vp_section = md.split("### Value Propositions", 1)[1].split("###", 1)[0]
    listed = [line for line in vp_section.splitlines() if line.startswith("- ")]
    assert len(listed) == 15
    assert listed[0] == f"- {FIXTURE_ITEM}"


def test_format_available_items_tags_model_ids_from_context_json():
    items = {"revenue_streams": [FIXTURE_ITEM, "Subscription billing"]}
    context = json.dumps({
        "citation_format": "[Model #<model_id>]",
        "reference_models": [
            {
                "model_id": 1,
                "title": "Uber",
                "blocks": {"Revenue Streams": [FIXTURE_ITEM]},
            },
            {
                "model_id": 2,
                "title": "Spotify",
                "blocks": {"Revenue Streams": ["Subscription billing"]},
            },
        ],
    })
    md = format_available_items(items, context_json=context)
    assert f"{FIXTURE_ITEM} [Model #1]" in md
    assert "Subscription billing [Model #2]" in md


def test_generation_prompt_contains_available_items_and_fixture_item():
    results = [
        (
            _doc(
                "Uber",
                {
                    "revenue_streams": [FIXTURE_ITEM, "Not available"],
                    "value_propositions": ["On-demand rides"],
                },
            ),
            0.2,
        )
    ]
    by_block = RAGApplication._extract_context_items_by_block(results)
    md = format_available_items(by_block)
    prompt = generation_query_prompt(
        '{"reference_models": []}',
        "Create a BMC for a rural rideshare",
        available_items_md=md,
    )
    assert AVAILABLE_ITEMS_HEADING in prompt
    assert FIXTURE_ITEM in prompt
    assert "On-demand rides" in prompt
    assert "Not available" not in prompt


def test_prompt_template_two_arg_signature_still_works():
    prompt = generation_query_prompt("{}", "Create a BMC for an AI fitness app")
    assert "Business Model Canvas" in prompt
    assert f"## {AVAILABLE_ITEMS_HEADING}" not in prompt
    info = information_query_prompt("{}", "What is Stripe's business model?")
    assert "User Question:" in info


def test_grounding_instruction_uses_shared_generic_filler_list():
    banned = format_banned_phrases()
    assert "NEVER use these" in banned
    assert "innovative solutions" in banned
    assert banned in GROUNDING_INSTRUCTION
    for phrase in GENERIC_FILLER:
        assert f'"{phrase}"' in GROUNDING_INSTRUCTION


def test_available_items_markdown_applies_to_generation_and_unknown_company():
    items = {"value_propositions": [FIXTURE_ITEM]}
    full = RAGApplication._available_items_markdown(
        items, "{}", config_key="generation", is_unknown_company=False
    )
    unknown = RAGApplication._available_items_markdown(
        items, "{}", config_key="information", is_unknown_company=True
    )
    known = RAGApplication._available_items_markdown(
        items, "{}", config_key="information", is_unknown_company=False
    )
    advisory = RAGApplication._available_items_markdown(
        items, "{}", config_key="advisory", is_unknown_company=False
    )

    assert AVAILABLE_ITEMS_HEADING in full
    assert FIXTURE_ITEM in full
    assert AVAILABLE_ITEMS_HEADING in unknown
    assert known == ""
    assert "PREFERRED ITEMS" in advisory
    assert FIXTURE_ITEM in advisory


def test_render_user_prompt_falls_back_when_template_is_two_arg_only():
    md = format_available_items({"channels": ["Mobile app"]})

    def legacy(context: str, query: str) -> str:
        return f"{query} :: {context}"

    assembled = RAGApplication._render_user_prompt(
        legacy, "{}", "Create a BMC for X", md
    )
    assert AVAILABLE_ITEMS_HEADING in assembled
    assert "Mobile app" in assembled
