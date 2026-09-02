"""Shared fixtures: isolated SQLite store and rate-limiter reset."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audit_store
from security import reset_rate_limiter


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_STORE", str(tmp_path / "ragbmc.sqlite"))
    monkeypatch.setenv("AUDIT_ANCHOR_SINKS", "jira")
    monkeypatch.setenv("JIRA_AUDIT_DRY_RUN", "true")
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "60")
    audit_store.close_store()
    audit_store.init_store()
    reset_rate_limiter()
    yield tmp_path
    audit_store.close_store()
    reset_rate_limiter()
