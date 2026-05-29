"""Tests for block-aware semantic grounding precision."""

import numpy as np
import pytest

from langchain_core.documents import Document

from bmc_validator import (
    GROUNDED_THRESHOLD,
    INFERRED_THRESHOLD,
    validate_bmc_output,
)
from rag_service import RAGApplication


def _doc(title: str, blocks: dict) -> Document:
    return Document(page_content=f"Business Model: {title}", metadata={"title": title, "full_data": blocks})


def test_extract_context_items_by_block_groups_by_block():
    results = [
        (
            _doc(
                "Uber",
                {
                    "revenue_streams": ["Marketplace commission", "Surge pricing"],
                    "key_partnerships": ["Drivers", "Cities"],
                },
            ),
            0.4,
        ),
    ]
    by_block = RAGApplication._extract_context_items_by_block(results)
    assert by_block["revenue_streams"] == ["Marketplace commission", "Surge pricing"]
    assert by_block["key_partnerships"] == ["Drivers", "Cities"]


def test_block_aware_scorer_prefers_same_block():
    """A two-arg scorer must receive the block name and use same-block evidence."""
    seen_blocks = []

    def block_scorer(item: str, block=None) -> float:
        seen_blocks.append(block)
        # High only when scored against the matching block
        return 0.9 if block == "revenue_streams" else 0.1

    blocks = {"revenue_streams": ["Commission per ride"]}
    report = validate_bmc_output(
        blocks,
        retrieved_context="ignored",
        confidence_scorer=block_scorer,
    )

    assert "revenue_streams" in seen_blocks
    assert report.hallucination_count == 0
    assert report.blocks["revenue_streams"].grounded_items[0][1] == 0.9


def test_one_arg_scorer_still_supported():
    """Legacy single-arg scorers must keep working (backward compatibility)."""
    report = validate_bmc_output(
        {"channels": ["Mobile app"]},
        retrieved_context="ignored",
        confidence_scorer=lambda item: 0.8,
    )
    assert report.blocks["channels"].grounded_items[0][1] == 0.8


def test_semantic_scorer_downweights_cross_block(monkeypatch):
    """An item matching only a different block should score lower than a same-block match."""

    # Deterministic fake embeddings: map known phrases to orthogonal-ish vectors.
    vocab = {
        "commission per trip": [1.0, 0.0, 0.0],
        "marketplace commission": [0.95, 0.1, 0.0],  # same concept, revenue block
        "independent drivers": [0.0, 1.0, 0.0],       # partnerships block
    }

    class FakeEmbeddings:
        def embed_documents(self, texts):
            out = []
            for t in texts:
                key = t.strip().lower()
                out.append(vocab.get(key, [0.0, 0.0, 1.0]))
            return out

    app = RAGApplication.__new__(RAGApplication)

    class _RS:
        embeddings = FakeEmbeddings()

    app.rag_service = _RS()

    context_by_block = {
        "revenue_streams": ["Marketplace commission"],
        "key_partnerships": ["Independent drivers"],
    }
    scorer = app._make_semantic_scorer(context_by_block, ["Commission per trip"])
    assert scorer is not None

    # Same block (revenue) → high similarity to "marketplace commission"
    same_block = scorer("Commission per trip", "revenue_streams")
    # Wrong block (partnerships) → only cross-block penalized global similarity
    wrong_block = scorer("Commission per trip", "key_partnerships")

    assert same_block > wrong_block
    assert same_block >= GROUNDED_THRESHOLD


def test_thresholds_are_calibrated_for_embeddings():
    assert INFERRED_THRESHOLD < GROUNDED_THRESHOLD
    assert 0.25 <= INFERRED_THRESHOLD <= 0.4
    assert 0.4 <= GROUNDED_THRESHOLD <= 0.55
