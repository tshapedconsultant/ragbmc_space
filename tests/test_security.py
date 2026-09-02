"""Rate limit and API-token gates for the REST surface."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from security import enforce_rate_limit, require_api_token, reset_rate_limiter


def _app():
    app = FastAPI()

    @app.post("/search_and_answer")
    def search(request: Request):
        require_api_token(request)
        enforce_rate_limit(request, "search")
        return {"ok": True}

    return app


def test_open_when_token_unset(isolated_store, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    reset_rate_limiter()
    client = TestClient(_app())
    assert client.post("/search_and_answer").status_code == 200


def test_auth_required_when_token_set(isolated_store, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    reset_rate_limiter()
    client = TestClient(_app())
    assert client.post("/search_and_answer").status_code == 401
    denied = client.post("/search_and_answer", headers={"X-API-Key": "wrong"})
    assert denied.status_code == 401
    ok = client.post("/search_and_answer", headers={"X-API-Key": "secret-token"})
    assert ok.status_code == 200
    bearer = client.post(
        "/search_and_answer",
        headers={"Authorization": "Bearer secret-token"},
    )
    assert bearer.status_code == 200


def test_rate_limit_per_ip(isolated_store, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "3")
    reset_rate_limiter()
    client = TestClient(_app())
    assert client.post("/search_and_answer").status_code == 200
    assert client.post("/search_and_answer").status_code == 200
    assert client.post("/search_and_answer").status_code == 200
    limited = client.post("/search_and_answer")
    assert limited.status_code == 429
    assert limited.json()["detail"] == "Rate limit exceeded"
