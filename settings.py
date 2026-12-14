"""Environment-backed settings for API, audit store, and external anchors."""

from __future__ import annotations

import os
from ipaddress import ip_network
from typing import List


CANVAS_PERSISTENCE_DISABLED = (
    "Canvas persistence is disabled (ALLOW_CANVAS_PERSISTENCE=false). "
    "JSONL, FAISS, and SQLite on local disk are not durable on multi-instance Cloud Run."
)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def data_store() -> str:
    return _env("DATA_STORE", "data/ragbmc.sqlite")


def api_access_token() -> str:
    return _env("API_ACCESS_TOKEN")


def enable_gradio_ui() -> bool:
    """Local default on. Set false for API-only Cloud Run."""
    return _env_bool("ENABLE_GRADIO_UI", True)


def allow_canvas_persistence() -> bool:
    """Local default on. Set false for public/multi-instance deploys."""
    return _env_bool("ALLOW_CANVAS_PERSISTENCE", True)


def gradio_username() -> str:
    return _env("GRADIO_USERNAME", "api") or "api"


def gradio_password() -> str:
    """HTTP Basic password for the Gradio UI. Defaults to API_ACCESS_TOKEN."""
    return _env("GRADIO_PASSWORD") or api_access_token()


def api_rate_limit_per_minute() -> int:
    raw = _env("API_RATE_LIMIT_PER_MINUTE", "60")
    try:
        return max(1, int(raw))
    except ValueError:
        return 60


def trusted_proxy_networks():
    raw = _env("TRUSTED_PROXIES")
    if not raw:
        return ()
    networks = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            networks.append(ip_network(part, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def audit_anchor_sinks() -> List[str]:
    raw = _env("AUDIT_ANCHOR_SINKS", "jira")
    allowed = {"jira", "rekor", "s3"}
    sinks = []
    for part in raw.split(","):
        name = part.strip().lower()
        if name in allowed and name not in sinks:
            sinks.append(name)
    return sinks


def jira_audit_dry_run() -> bool:
    return _env("JIRA_AUDIT_DRY_RUN", "true").lower() not in {"0", "false", "no"}


def jira_base_url() -> str:
    return _env("JIRA_BASE_URL").rstrip("/")


def jira_issue_key() -> str:
    return _env("JIRA_AUDIT_ISSUE_KEY")


def jira_email() -> str:
    return _env("JIRA_EMAIL")


def jira_api_token() -> str:
    return _env("JIRA_API_TOKEN")


def rekor_enabled() -> bool:
    return _env("AUDIT_REKOR_ENABLED", "false").lower() in {"1", "true", "yes"}


def rekor_url() -> str:
    return _env("AUDIT_REKOR_URL", "https://rekor.sigstore.dev").rstrip("/")


def s3_bucket() -> str:
    return _env("AUDIT_ANCHOR_S3_BUCKET")


def s3_prefix() -> str:
    return _env("AUDIT_ANCHOR_S3_PREFIX", "ragbmc-audit")


def s3_region() -> str:
    return _env("AWS_REGION", "us-east-1")


def s3_endpoint_url() -> str:
    return _env("AWS_ENDPOINT_URL")


def aws_access_key_id() -> str:
    return _env("AWS_ACCESS_KEY_ID")


def aws_secret_access_key() -> str:
    return _env("AWS_SECRET_ACCESS_KEY")


def s3_object_lock_mode() -> str:
    return _env("AUDIT_ANCHOR_S3_OBJECT_LOCK_MODE")


def s3_object_lock_retain_days() -> int:
    raw = _env("AUDIT_ANCHOR_S3_OBJECT_LOCK_RETAIN_DAYS", "365")
    try:
        return max(1, int(raw))
    except ValueError:
        return 365
