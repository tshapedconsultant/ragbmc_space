"""Canvas JSONL/FAISS persistence: disable flag and concurrent write lock."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi.testclient import TestClient

import settings
from api import create_app
from persist_lock import ExclusiveFileLock, canvas_persist_lock
from test_e2e import _build_rag_app


def _model(name: str) -> dict:
    return {
        "instruction": f"Business Model Canvas of {name}",
        "output": (
            "Value Propositions: Test value, Second value; "
            "Customer Segments: Testers, Analysts; "
            "Revenue Streams: Fees, Subscriptions"
        ),
    }


def test_save_canvas_forbidden_when_persistence_disabled(isolated_store, tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_CANVAS_PERSISTENCE", "false")
    data_path = str(tmp_path / "models.jsonl")
    rag_app = _build_rag_app(data_path)
    client = TestClient(create_app(rag_app, mount_ui=False))

    response = client.post("/search_and_answer", json={"query": "Create a BMC for an AI fitness coach", "top_k": 3})
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]

    denied = client.post(f"/save-canvas/{session_id}")
    assert denied.status_code == 403
    assert "ALLOW_CANVAS_PERSISTENCE" in denied.json()["detail"]
    assert not Path(data_path).exists()

    message, success = rag_app.validate_and_save_model(_model("Blocked"), session_id=session_id)
    assert success is False
    assert "ALLOW_CANVAS_PERSISTENCE" in message
    assert not Path(data_path).exists()


def test_concurrent_saves_do_not_corrupt_jsonl(isolated_store, tmp_path):
    data_path = str(tmp_path / "models.jsonl")
    rag_app = _build_rag_app(data_path)
    errors = []

    def save_one(n: int) -> None:
        try:
            ok = rag_app.save_model_to_json(_model(f"Thread{n}"), file_path=data_path)
            if not ok:
                errors.append(f"save_{n}_failed")
        except Exception as exc:  # noqa: BLE001 — collect for assertion
            errors.append(str(exc))

    threads = [threading.Thread(target=save_one, args=(n,)) for n in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    lines = [json.loads(line) for line in Path(data_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    names = {row["instruction"] for row in lines}
    assert names == {
        "Business Model Canvas of Thread1",
        "Business Model Canvas of Thread2",
    }


def test_exclusive_file_lock_serializes_writers(tmp_path):
    target = str(tmp_path / "models.jsonl")
    order = []

    def hold(name: str) -> None:
        with canvas_persist_lock():
            with ExclusiveFileLock(target):
                order.append(f"{name}-in")
                order.append(f"{name}-out")

    threads = [threading.Thread(target=hold, args=("a",)), threading.Thread(target=hold, args=("b",))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert order in (["a-in", "a-out", "b-in", "b-out"], ["b-in", "b-out", "a-in", "a-out"])
    assert Path(f"{target}.lock").exists()


def test_persistence_flag_defaults_true(isolated_store, monkeypatch):
    monkeypatch.delenv("ALLOW_CANVAS_PERSISTENCE", raising=False)
    assert settings.allow_canvas_persistence() is True
    monkeypatch.setenv("ALLOW_CANVAS_PERSISTENCE", "false")
    assert settings.allow_canvas_persistence() is False
