"""Pytest suite for query classification."""

import pytest

from query_classifier import classify_query, QueryType


CLASSIFICATION_CASES = [
    ("What is Deloitte's business model?", QueryType.INFORMATION),
    ("Tell me about Stripe's revenue streams", QueryType.INFORMATION),
    ("Explain how Netflix makes money", QueryType.INFORMATION),
    ("Describe the consulting business model", QueryType.INFORMATION),
    ("How can I monetize a fintech app?", QueryType.ADVISORY),
    ("What partnerships should I pursue?", QueryType.ADVISORY),
    ("I need help with pricing strategy", QueryType.ADVISORY),
    ("Should I use subscription or freemium?", QueryType.ADVISORY),
    ("What's the best way to price a SaaS product?", QueryType.ADVISORY),
    ("Create a BMC for an AI fitness app", QueryType.GENERATION),
    ("Business model for sustainable food delivery", QueryType.GENERATION),
    ("Digital banking platform for small businesses", QueryType.GENERATION),
    ("AI coaching platform", QueryType.GENERATION),
    ("Help me understand revenue models", QueryType.ADVISORY),
]


@pytest.mark.parametrize("query,expected", CLASSIFICATION_CASES)
def test_classification(query, expected):
    result = classify_query(query)
    assert result.query_type == expected, (
        f"Query: {query!r}\n"
        f"Expected: {expected.value}, Got: {result.query_type.value}\n"
        f"Confidence: {result.confidence:.2f}, Reasoning: {result.reasoning}"
    )
