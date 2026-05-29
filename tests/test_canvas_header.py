"""Tests for dynamic canvas header with company name."""
from gradio_ui import (
    _company_label_from_session,
    _format_canvas_header,
)


def test_canvas_header_includes_company_name():
    session = {
        "company_name": "taxi.me",
        "model": {"instruction": "Business Model Canvas of taxi.me", "output": ""},
    }
    label = _company_label_from_session(session)
    header = _format_canvas_header(label)
    assert "taxi.me — Interactive Business Model Canvas" in header


def test_canvas_header_generic_when_empty():
    header = _format_canvas_header(None)
    assert header.startswith("### **Interactive Business Model Canvas**")
    assert "—" not in header.split("\n")[0]
