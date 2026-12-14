"""API key auth and per-IP / per-key rate limiting for search endpoints."""

from __future__ import annotations

import base64
import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque
from ipaddress import ip_address
from typing import Deque, Dict, List, Optional

from fastapi import HTTPException, Request

import settings

RATE_LIMIT_WINDOW = 60.0

_lock = threading.Lock()
_rate_hits: Dict[str, Deque[float]] = defaultdict(deque)


def _ip_in_networks(ip: str, networks) -> bool:
    if not ip or not networks:
        return False
    try:
        addr = ip_address(ip)
    except ValueError:
        return False
    return any(addr in network for network in networks)


def client_ip(request: Request) -> str:
    """Peer address, unless the peer is in TRUSTED_PROXIES."""
    peer = request.client.host if request.client else ""
    networks = settings.trusted_proxy_networks()
    if not networks or not peer or not _ip_in_networks(peer, networks):
        return peer or "unknown"

    forwarded = (request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip") or "").strip()
    hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
    if not hops:
        return peer
    for hop in reversed(hops):
        if not _ip_in_networks(hop, networks):
            return hop
    return hops[0]


def _header_bearer(request: Request) -> Optional[str]:
    raw = (request.headers.get("Authorization") or "").strip()
    if raw.lower().startswith("bearer "):
        return raw[7:].strip()
    return None


def provided_api_token(request: Request) -> Optional[str]:
    return (
        request.headers.get("X-API-Key")
        or request.headers.get("X-API-Token")
        or _header_bearer(request)
    )


def tokens_match(provided: Optional[str], expected: str) -> bool:
    if not expected or not provided:
        return False
    if len(provided) != len(expected):
        secrets.compare_digest(expected, expected)
        return False
    return secrets.compare_digest(provided, expected)


def require_api_token(request: Request) -> None:
    """Gate REST endpoints when API_ACCESS_TOKEN is set. Unset = local demo."""
    expected = settings.api_access_token()
    if not expected:
        return
    if not tokens_match(provided_api_token(request), expected):
        raise HTTPException(status_code=401, detail="API token required")


def _basic_credentials(request: Request) -> tuple[Optional[str], Optional[str]]:
    raw = (request.headers.get("Authorization") or "").strip()
    if not raw.lower().startswith("basic "):
        return None, None
    try:
        decoded = base64.b64decode(raw[6:].strip()).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None, None
    user, _, password = decoded.partition(":")
    return user, password


def gradio_auth_dependency(request: Request) -> Optional[str]:
    """Gradio mount gate when API_ACCESS_TOKEN is set. None → 401.

    Accepts the same API token headers as REST, or HTTP Basic
    (GRADIO_USERNAME / GRADIO_PASSWORD, password defaulting to the token).
    """
    expected = settings.api_access_token()
    if not expected:
        return "anonymous"
    if tokens_match(provided_api_token(request), expected):
        return "api"
    user, password = _basic_credentials(request)
    if user is None or password is None:
        return None
    if tokens_match(user, settings.gradio_username()) and tokens_match(
        password, settings.gradio_password()
    ):
        return user
    return None


def enforce_gradio_rate_limit(request, bucket: str = "search") -> None:
    """Rate-limit Gradio handlers with the same IP/key buckets as REST."""
    starlette_req = getattr(request, "request", request)
    if starlette_req is not None and hasattr(starlette_req, "headers"):
        enforce_rate_limit(starlette_req, bucket)
        return
    host = "unknown"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) or host
    headers = getattr(request, "headers", {}) or {}
    token = None
    if hasattr(headers, "get"):
        token = headers.get("x-api-key") or headers.get("X-API-Key") or headers.get("x-api-token")
    enforce_rate_limit_key(f"{bucket}:{host}{_token_bucket_suffix(token)}")


def _expire_rate_hits(now: float) -> None:
    empty: List[str] = []
    for key, hits in _rate_hits.items():
        while hits and now - hits[0] > RATE_LIMIT_WINDOW:
            hits.popleft()
        if not hits:
            empty.append(key)
    for key in empty:
        del _rate_hits[key]


def _token_bucket_suffix(token: Optional[str]) -> str:
    if not token:
        return ""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    return f":key:{digest}"


def enforce_rate_limit(request: Request, bucket: str = "search") -> None:
    """Limit by client IP, and additionally by API key when one is presented."""
    ip = client_ip(request)
    suffix = _token_bucket_suffix(provided_api_token(request))
    enforce_rate_limit_key(f"{bucket}:{ip}{suffix}")


def enforce_rate_limit_key(key: str) -> None:
    now = time.monotonic()
    limit = settings.api_rate_limit_per_minute()
    with _lock:
        _expire_rate_hits(now)
        hits = _rate_hits[key]
        if len(hits) >= limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        hits.append(now)


def reset_rate_limiter() -> None:
    """Drop in-memory buckets (tests)."""
    with _lock:
        _rate_hits.clear()
