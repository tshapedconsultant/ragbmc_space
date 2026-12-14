"""In-process and exclusive file locks for JSONL / FAISS canvas writes.

The lock serializes writers. It is not a transaction and not a distributed lock:

- Each process holds its own in-memory FAISS index.
- A process can wait on the lock, then save an index built from a stale copy.
- JSONL and FAISS are not one atomic transaction (FAISS save can succeed and
  the JSONL write can still fail).
- Tests cover threads sharing one instance and file exclusion, not two
  processes with independent FAISS indexes.
- Public/multi-instance Cloud Run must set ALLOW_CANVAS_PERSISTENCE=false.
- That flag blocks canvas save to JSONL/FAISS (403). Queries still write
  sessions and audit events to SQLite. It does not disable all disk writes.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import os
import threading
from types import TracebackType
from typing import Optional, Type

_CANVAS_PERSIST_LOCK = threading.RLock()


def canvas_persist_lock() -> threading.RLock:
    """Process-wide lock around JSONL append + FAISS merge/save."""
    return _CANVAS_PERSIST_LOCK


class ExclusiveFileLock:
    """Cross-process lock file next to the JSONL path (Windows + POSIX)."""

    def __init__(self, target_path: str):
        self._lock_path = f"{target_path}.lock"
        self._fh = None

    def __enter__(self) -> "ExclusiveFileLock":
        parent = os.path.dirname(os.path.abspath(self._lock_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(self._lock_path, "a+b")
        if os.name == "nt":
            import msvcrt

            if self._fh.tell() == 0:
                self._fh.write(b"\0")
                self._fh.flush()
            self._fh.seek(0)
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None
