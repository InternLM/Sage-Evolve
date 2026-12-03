"""Atomic pipeline state persistence and iteration-level file locking."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.core.stages import ordered_stage_ids


def utc_now() -> str:

    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _exists_resilient(path: Path, *, attempts: int = 5, base_delay: float = 0.5) -> bool:

    for attempt in range(attempts):
        if path.exists():
            return True
        if attempt == attempts - 1:
            return False
        try:
            os.listdir(path.parent)
        except OSError:
            pass
        time.sleep(base_delay * (2 ** attempt))
    return False


def atomic_write_json(path: Path, value: Any) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class StateStore:

    def __init__(self, config: PipelineConfig):

        self.config = config
        self.path = config.iteration_root / ".pipeline" / "state.json"

    def load_or_create(self) -> dict[str, Any]:

        if _exists_resilient(self.path):
            return json.loads(self.path.read_text(encoding="utf-8"))
        now = utc_now()
        state = {
            "schema_version": "1.0",
            "campaign_id": self.config.campaign_id,
            "iteration_id": self.config.iteration_id,
            "config_path": str(self.config.path),
            "created_at": now,
            "updated_at": now,
            "stages": {
                stage_id: {
                    "status": "pending" if stage_id in self.config.enabled_stages else "skipped",
                    "attempts": 0,
                    "failure_attempts": 0,
                    "summary": "" if stage_id in self.config.enabled_stages else "disabled by config",
                    "outputs": {},
                    "artifacts": [],
                }
                for stage_id in ordered_stage_ids()
            },
        }
        self.save(state)
        return state

    def save(self, state: dict[str, Any]) -> None:

        state["updated_at"] = utc_now()
        atomic_write_json(self.path, state)


class RunLock(AbstractContextManager["RunLock"]):

    def __init__(self, path: Path):

        self.path = path
        self.handle = None

    def __enter__(self) -> "RunLock":

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.handle.close()
            raise RuntimeError(f"another pipeline process holds {self.path}") from exc
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(f"pid={os.getpid()} started_at={utc_now()}\n")
        self.handle.flush()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:

        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()
