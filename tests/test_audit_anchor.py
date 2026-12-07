"""Isolated evidence sinks. HTTP is faked; nothing is sent to Jira, Rekor, or S3."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

import audit_anchor
import audit_store


ROOT = "ab" * 32


class _Response:
    def __init__(self, payload=None, status_code=200, headers=None, error=None):
        self._payload = {} if payload is None else payload
        self.status_code = status_code
        self.headers = headers or {}
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._payload


class _Client:
    def __init__(self, response):
        self.response = response
        self.posts = []
        self.puts = []

    def post(self, url, json=None, headers=None, auth=None):
        self.posts.append({"url": url, "json": json, "auth": auth, "headers": headers})
        return self.response

    def put(self, url, content=None, headers=None):
        self.puts.append({"url": url, "content": content, "headers": headers})
        return self.response

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_rekor_response_parser_accepts_flat_and_nested_entries():
    flat = audit_anchor.parse_rekor_response(
        {
            "uuid": "flat-id",
            "logIndex": 4,
            "integratedTime": 10,
            "logID": "log",
            "verification": {"signedEntryTimestamp": "stamp"},
        }
    )
    assert flat["uuid"] == "flat-id"
    assert flat["log_index"] == 4
    assert flat["signed_entry_timestamp"] == "stamp"

    nested = audit_anchor.parse_rekor_response({"nested-id": {"logIndex": 8, "verification": {}}})
    assert nested["uuid"] == "nested-id"
    assert nested["log_index"] == 8

    with pytest.raises(ValueError, match="empty Rekor"):
        audit_anchor.parse_rekor_response({})
    with pytest.raises(ValueError, match="missing uuid"):
        audit_anchor.parse_rekor_response({"": {}})


def test_rekor_entry_signs_when_cryptography_imports_and_falls_back_when_it_does_not(monkeypatch):
    signed = audit_anchor.build_rekor_entry(ROOT)
    assert signed["kind"] == "hashedrekord"
    assert signed["spec"]["data"]["hash"] == {"algorithm": "sha256", "value": ROOT}
    assert signed["spec"]["signature"]["content"]

    real_import = __import__

    def block_cryptography(name, *args, **kwargs):
        if name == "cryptography" or name.startswith("cryptography."):
            raise ImportError("cryptography blocked for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", block_cryptography)
    fallback = audit_anchor.build_rekor_entry(ROOT)
    public = base64.b64decode(fallback["spec"]["signature"]["publicKey"]["content"])
    assert b"install cryptography" in public


def test_submit_rekor_posts_the_entry_and_keeps_the_destination():
    client = _Client(
        _Response({"uuid": "uploaded", "logIndex": 3, "verification": {"signedEntryTimestamp": "stamp"}})
    )
    parsed = audit_anchor.submit_rekor(ROOT, url="https://rekor.example/base/", client=client)
    assert parsed["uuid"] == "uploaded"
    assert parsed["destination"] == "https://rekor.example/base"
    assert client.posts[0]["url"] == "https://rekor.example/base/api/v1/log/entries"
    assert client.posts[0]["json"]["kind"] == "hashedrekord"


def test_rekor_sink_refuses_when_disabled_and_records_a_uuid_when_enabled(monkeypatch):
    monkeypatch.delenv("AUDIT_REKOR_ENABLED", raising=False)
    refused = audit_anchor.run_rekor_sink(ROOT)
    assert refused["status"] == "failed"
    assert refused["error"] == "rekor_not_configured"

    monkeypatch.setenv("AUDIT_REKOR_ENABLED", "true")
    monkeypatch.setenv("AUDIT_REKOR_URL", "https://rekor.example")
    monkeypatch.setattr(
        audit_anchor,
        "submit_rekor",
        lambda root_hash, *, url, client=None: {"uuid": "live-id", "destination": url, "root": root_hash},
    )
    anchored = audit_anchor.run_rekor_sink(ROOT)
    assert anchored["status"] == "anchored"
    assert anchored["external_ref"] == "rekor:live-id"


def test_jira_dry_run_is_the_default_and_live_comment_records_the_id(monkeypatch):
    monkeypatch.setenv("JIRA_AUDIT_DRY_RUN", "true")
    dry = audit_anchor.run_jira_sink("session", ROOT, 2, 9)
    assert dry["status"] == "anchored"
    assert dry["external_ref"] == "jira:dry-run:seq=2"
    assert dry["verification"]["dry_run"] is True

    monkeypatch.setenv("JIRA_AUDIT_DRY_RUN", "false")
    monkeypatch.delenv("JIRA_BASE_URL", raising=False)
    still_dry = audit_anchor.run_jira_sink("session", ROOT, 3, 9)
    assert still_dry["verification"]["dry_run"] is True

    monkeypatch.setenv("JIRA_BASE_URL", "https://jira.example")
    monkeypatch.setenv("JIRA_AUDIT_ISSUE_KEY", "RAG-7")
    monkeypatch.setenv("JIRA_EMAIL", "audit@example.com")
    monkeypatch.setenv("JIRA_API_TOKEN", "not-a-real-token")
    client = _Client(_Response({"id": "440"}))
    monkeypatch.setattr(audit_anchor, "_http_client", lambda _timeout: client)
    live = audit_anchor.run_jira_sink("session", ROOT, 4, 11)
    assert live["status"] == "anchored"
    assert live["external_ref"] == "jira:RAG-7#comment-440"
    assert live["verification"]["dry_run"] is False
    assert client.posts[0]["url"] == "https://jira.example/rest/api/3/issue/RAG-7/comment"
    assert client.posts[0]["auth"] == ("audit@example.com", "not-a-real-token")

    failed_client = _Client(_Response(error=httpx.ConnectError("jira down")))
    monkeypatch.setattr(audit_anchor, "_http_client", lambda _timeout: failed_client)
    failed = audit_anchor.run_jira_sink("session", ROOT, 5, 11)
    assert failed["status"] == "failed"
    assert failed["external_ref"] is None
    assert "jira down" in failed["error"]


def test_s3_sink_refuses_missing_config_and_signs_a_locked_put(monkeypatch):
    monkeypatch.delenv("AUDIT_ANCHOR_S3_BUCKET", raising=False)
    missing = audit_anchor.run_s3_sink("session", ROOT, 1, 2, "prev", "2026-12-07T00:00:00Z")
    assert missing["error"] == "s3_not_configured"

    monkeypatch.setenv("AUDIT_ANCHOR_S3_BUCKET", "evidence")
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    no_keys = audit_anchor.run_s3_sink("session", ROOT, 1, 2, "prev", "2026-12-07T00:00:00Z")
    assert no_keys["error"] == "s3_credentials_missing"

    direct = audit_anchor.build_s3_object_url("evidence", "root hash.json", "", "eu-west-1")
    assert direct == "https://evidence.s3.eu-west-1.amazonaws.com/root hash.json"
    proxied = audit_anchor.build_s3_object_url("evidence", "/anchors/root.json", "http://minio:9000", "eu-west-1")
    assert proxied == "http://minio:9000/evidence/anchors/root.json"

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA_TEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio:9000")
    monkeypatch.setenv("AUDIT_ANCHOR_S3_PREFIX", "anchors")
    monkeypatch.setenv("AUDIT_ANCHOR_S3_OBJECT_LOCK_MODE", "GOVERNANCE")
    monkeypatch.setenv("AUDIT_ANCHOR_S3_OBJECT_LOCK_RETAIN_DAYS", "0")
    monkeypatch.setattr(audit_anchor, "submit_s3", _recording_submit)
    anchored = audit_anchor.run_s3_sink("session", ROOT, 6, 12, "prev-root", "2026-12-07T00:00:00Z")
    assert anchored["status"] == "anchored"
    assert anchored["external_ref"].startswith("http://minio:9000/evidence/anchors/")
    body = json.loads(_recording_submit.body.decode("utf-8"))
    assert body["root_hash"] == ROOT
    assert body["prev_root"] == "prev-root"
    assert _recording_submit.object_lock_mode == "GOVERNANCE"


def _recording_submit(body, **kwargs):
    _recording_submit.body = body
    _recording_submit.object_lock_mode = kwargs["object_lock_mode"]
    return {
        "destination": f"{kwargs['endpoint_url'].rstrip('/')}/{kwargs['bucket']}/{kwargs['key']}",
        "etag": '"abc"',
        "status_code": 200,
        "object_lock_mode": kwargs["object_lock_mode"],
    }


def test_submit_s3_signs_the_put_and_requests_object_lock():
    client = _Client(_Response(status_code=200, headers={"ETag": '"etag-1"'}))
    result = audit_anchor.submit_s3(
        b'{"root_hash":"ab"}',
        bucket="evidence",
        key="anchors/root.json",
        region="eu-west-1",
        access_key="AKIA_TEST",
        secret_key="secret",
        endpoint_url="http://minio:9000",
        object_lock_mode="COMPLIANCE",
        object_lock_retain_days=0,
        client=client,
    )
    assert result["etag"] == '"etag-1"'
    assert result["object_lock_mode"] == "COMPLIANCE"
    headers = client.puts[0]["headers"]
    assert headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
    assert headers["x-amz-object-lock-mode"] == "COMPLIANCE"
    assert "x-amz-object-lock-retain-until-date" in headers
    assert "content-md5" in headers
    assert client.puts[0]["url"] == "http://minio:9000/evidence/anchors/root.json"


def test_dispatch_records_unknown_sinks_and_swallows_sink_errors(monkeypatch):
    rows = [
        {
            "id": 1,
            "sink": "mystery",
            "root_hash": ROOT,
            "seq": 1,
            "event_id": 1,
            "prev_root": "",
            "created_at": "2026-12-07T00:00:00Z",
        },
        {
            "id": 2,
            "sink": "jira",
            "root_hash": ROOT,
            "seq": 2,
            "event_id": 2,
            "prev_root": ROOT,
            "created_at": "2026-12-07T00:00:01Z",
        },
        {
            "id": 3,
            "sink": "rekor",
            "root_hash": ROOT,
            "seq": 3,
            "event_id": 3,
            "prev_root": ROOT,
            "created_at": "2026-12-07T00:00:02Z",
        },
        {
            "id": 4,
            "sink": "s3",
            "root_hash": ROOT,
            "seq": 4,
            "event_id": 4,
            "prev_root": ROOT,
            "created_at": "2026-12-07T00:00:03Z",
        },
    ]
    saved = []
    monkeypatch.setattr(audit_store, "list_pending_anchors", lambda _session: rows)

    def fail_jira(*_args, **_kwargs):
        raise RuntimeError("jira exploded")

    monkeypatch.setattr(audit_anchor, "run_jira_sink", fail_jira)
    monkeypatch.setattr(
        audit_anchor,
        "run_rekor_sink",
        lambda _root: {"status": "anchored", "external_ref": "rekor:dispatched", "verification": {"uuid": "dispatched"}},
    )
    monkeypatch.setattr(
        audit_anchor,
        "run_s3_sink",
        lambda *_args: {"status": "anchored", "external_ref": "s3:dispatched", "verification": {"etag": "dispatched"}},
    )

    def capture(anchor_id, *, status, external_ref, verification):
        saved.append({"id": anchor_id, "status": status, "external_ref": external_ref, "verification": verification})

    monkeypatch.setattr(audit_store, "update_anchor", capture)
    audit_anchor.dispatch_pending_anchors("session")
    assert saved[0]["status"] == "failed"
    assert saved[0]["external_ref"] is None
    assert saved[0]["verification"]["error"] == "unknown_sink:mystery"
    assert saved[1]["status"] == "failed"
    assert saved[1]["external_ref"] is None
    assert "jira exploded" in saved[1]["verification"]["error"]
    assert saved[2]["external_ref"] == "rekor:dispatched"
    assert saved[3]["external_ref"] == "s3:dispatched"
