"""Tests for structured JSON context builder."""

import json

from context_builder import build_structured_bmc_context


class FakeResult:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


def test_build_structured_bmc_context_groups_blocks():
    results = [
        (
            FakeResult(
                "Business Model: Spotify\nValue Propositions: Music streaming",
                {
                    "title": "Spotify",
                    "source": "database",
                    "full_data": {
                        "value_propositions": ["Music streaming", "Podcasts"],
                        "channels": ["Mobile app", "Web"],
                    },
                },
            ),
            0.12,
        )
    ]

    context = build_structured_bmc_context(results)
    data = json.loads(context)

    assert data["citation_format"].startswith("[Model #<model_id>]")
    assert len(data["reference_models"]) == 1
    model = data["reference_models"][0]
    assert model["model_id"] == 1
    assert model["title"] == "Spotify"
    assert model["blocks"]["Value Propositions"] == ["Music streaming", "Podcasts"]
    assert model["blocks"]["Channels"] == ["Mobile app", "Web"]


def test_build_structured_bmc_context_assigns_sequential_model_ids():
    results = [
        (FakeResult("A", {"title": "Alpha", "full_data": {"channels": ["App"]}}), 0.1),
        (FakeResult("B", {"title": "Beta", "full_data": {"channels": ["Web"]}}), 0.2),
    ]
    data = json.loads(build_structured_bmc_context(results))
    ids = [m["model_id"] for m in data["reference_models"]]
    assert ids == [1, 2]
    assert data["reference_models"][0]["title"] == "Alpha"
    assert data["reference_models"][1]["title"] == "Beta"
