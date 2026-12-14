"""Rate limit and API-token gates for the REST surface."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

import security
from security import (
    client_ip,
    enforce_gradio_rate_limit,
    enforce_rate_limit,
    enforce_rate_limit_key,
    require_api_token,
    reset_rate_limiter,
)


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


class _Request:
    def __init__(self, host, forwarded=""):
        self.client = type("Client", (), {"host": host})()
        self.headers = {"x-forwarded-for": forwarded} if forwarded else {}


def test_untrusted_peer_ignores_forwarded_header(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXIES", "10.0.0.0/8")
    assert client_ip(_Request("203.0.113.8", "198.51.100.9")) == "203.0.113.8"
    assert client_ip(_Request("not-an-ip", "198.51.100.9")) == "not-an-ip"


def test_trusted_proxy_uses_the_client_hop(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXIES", "10.0.0.0/8")
    seen = client_ip(_Request("10.0.0.4", "203.0.113.8, 10.0.0.4"))
    assert seen == "203.0.113.8"
    assert client_ip(_Request("10.0.0.4", "10.0.0.2, 10.0.0.3")) == "10.0.0.2"
    assert client_ip(_Request("10.0.0.4")) == "10.0.0.4"


def test_gradio_rate_limit_shares_rest_buckets(isolated_store, monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "2")
    reset_rate_limiter()
    rest = TestClient(_app())
    assert rest.post("/search_and_answer").status_code == 200
    assert rest.post("/search_and_answer").status_code == 200
    with pytest.raises(HTTPException) as exc:
        enforce_gradio_rate_limit(_Request("testclient"), "search")
    assert exc.value.status_code == 429


def test_gradio_rate_limit_allows_a_request_under_the_limit(isolated_store, monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "2")
    reset_rate_limiter()
    enforce_gradio_rate_limit(_Request("203.0.113.9"), "search")


class _InnerRequest:
    """Stand-in for a wrapper whose nested request is not a Starlette request."""


class _OuterRequest:
    def __init__(self, host, headers):
        self.request = _InnerRequest()
        self.client = type("Client", (), {"host": host})()
        self.headers = headers


def test_gradio_rate_limit_falls_back_when_inner_request_has_no_headers(isolated_store, monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "1")
    reset_rate_limiter()
    request = _OuterRequest("198.51.100.20", {"x-api-key": "secret-token"})
    enforce_gradio_rate_limit(request, "search")
    with pytest.raises(HTTPException) as exc:
        enforce_gradio_rate_limit(request, "search")
    assert exc.value.status_code == 429


def test_expired_rate_hits_are_dropped(monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "1")
    reset_rate_limiter()
    clock = {"now": 1_000.0}
    monkeypatch.setattr(security.time, "monotonic", lambda: clock["now"])
    enforce_rate_limit_key("search:203.0.113.8")
    clock["now"] = 1_000.0 + security.RATE_LIMIT_WINDOW + 1
    enforce_rate_limit_key("search:203.0.113.8")
