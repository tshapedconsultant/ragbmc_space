"""Gradio is off when ENABLE_GRADIO_UI=false, and gated when a token is set."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from api import create_app
from security import gradio_auth_dependency, reset_rate_limiter
from test_e2e import _build_rag_app


class _Req:
    def __init__(self, headers=None, client_host="203.0.113.8"):
        self.headers = headers or {}
        self.client = type("Client", (), {"host": client_host})()


def test_gradio_not_mounted_when_ui_disabled(isolated_store, tmp_path, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    monkeypatch.setenv("ENABLE_GRADIO_UI", "false")
    rag_app = _build_rag_app(str(tmp_path / "models.jsonl"))
    client = TestClient(create_app(rag_app, mount_ui=True))
    denied = client.get("/")
    assert denied.status_code == 404
    health = client.get("/health")
    assert health.status_code == 200


def test_unauthenticated_gradio_cannot_hit_search(isolated_store, tmp_path, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    monkeypatch.setenv("ENABLE_GRADIO_UI", "true")
    reset_rate_limiter()
    rag_app = _build_rag_app(str(tmp_path / "models.jsonl"))
    client = TestClient(create_app(rag_app, mount_ui=True))
    anonymous = client.get("/")
    assert anonymous.status_code == 401
    search = client.post("/search_and_answer", json={"query": "What is Deloitte's business model?"})
    assert search.status_code == 401
    allowed = client.get("/", headers={"X-API-Key": "secret-token"})
    assert allowed.status_code != 401


def test_gradio_auth_dependency_accepts_token_and_basic(isolated_store, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    assert gradio_auth_dependency(_Req({})) is None
    assert gradio_auth_dependency(_Req({"X-API-Key": "secret-token"})) == "api"
    assert gradio_auth_dependency(_Req({"Authorization": "Bearer secret-token"})) == "api"
    basic = base64.b64encode(b"api:secret-token").decode("ascii")
    assert gradio_auth_dependency(_Req({"Authorization": f"Basic {basic}"})) == "api"
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    assert gradio_auth_dependency(_Req({})) == "anonymous"


def test_gradio_auth_rejects_bad_basic_and_wrong_password(monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    assert gradio_auth_dependency(_Req({"Authorization": "Basic abc"})) is None
    not_utf8 = base64.b64encode(b"\xff\xfe").decode("ascii")
    assert gradio_auth_dependency(_Req({"Authorization": f"Basic {not_utf8}"})) is None
    wrong = base64.b64encode(b"api:nope").decode("ascii")
    assert gradio_auth_dependency(_Req({"Authorization": f"Basic {wrong}"})) is None
