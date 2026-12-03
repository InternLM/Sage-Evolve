"""Subprocess execution with stream capture, cooperative abort, and timeout cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, TextIO

from src.core.redaction import redact_text
from src.harness.contract import AbortRequested, AbortSignal


ABORT_POLL_SECONDS = 2.0

_TERM_GRACE_SECONDS = 20
_ABORT_GRACE_SECONDS = 10
_DRAIN_JOIN_SECONDS = 30

Sidecar = Callable[[threading.Event], None]


def wait_with_abort(
    process: "subprocess.Popen[str]",
    timeout_seconds: int,
    abort: "AbortSignal | None",
) -> int:

    if abort is None:
        return process.wait(timeout=timeout_seconds)
    deadline = time.monotonic() + timeout_seconds
    while True:
        if abort.is_set():
            raise AbortRequested()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout_seconds)
        try:
            return process.wait(timeout=min(ABORT_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            continue


def drain_stream(source: TextIO, destination: TextIO) -> None:

    for line in iter(source.readline, ""):
        destination.write(redact_text(line))
        destination.flush()
    source.close()


def _kill_process_group(process: "subprocess.Popen[str]", grace_seconds: int) -> int:

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait()


def run_child(
    command: list[str],
    prompt: str,
    environment: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_seconds: int,
    *,
    cwd: Path | None = None,
    abort: "AbortSignal | None" = None,
    sidecar: Sidecar | None = None,
    start_error_label: str = "agent",
) -> tuple[int, bool, str | None]:

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            start_new_session=True,
            **({"cwd": str(cwd)} if cwd is not None else {}),
        )
    except OSError as exc:
        return -1, False, f"could not start {start_error_label}: {exc}"

    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    with stdout_path.open("w", encoding="utf-8") as stdout_log, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_log:
        stdout_thread = threading.Thread(
            target=drain_stream, args=(process.stdout, stdout_log), daemon=True
        )
        stderr_thread = threading.Thread(
            target=drain_stream, args=(process.stderr, stderr_log), daemon=True
        )
        stdout_thread.start()
        stderr_thread.start()
        sidecar_stop = threading.Event()
        sidecar_thread: threading.Thread | None = None
        if sidecar is not None:
            sidecar_thread = threading.Thread(
                target=sidecar, args=(sidecar_stop,), daemon=True
            )
            sidecar_thread.start()

        def _stop_sidecar() -> None:
            sidecar_stop.set()
            if sidecar_thread is not None:
                sidecar_thread.join(timeout=_ABORT_GRACE_SECONDS)

        try:
            process.stdin.write(prompt)
            process.stdin.close()
        except BrokenPipeError:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        timed_out = False
        try:
            return_code = wait_with_abort(process, timeout_seconds, abort)
        except subprocess.TimeoutExpired:
            timed_out = True
            return_code = _kill_process_group(process, _TERM_GRACE_SECONDS)
        except BaseException:
            if process.poll() is None:
                _kill_process_group(process, _ABORT_GRACE_SECONDS)
            _stop_sidecar()
            stdout_thread.join(timeout=_DRAIN_JOIN_SECONDS)
            stderr_thread.join(timeout=_DRAIN_JOIN_SECONDS)
            raise
        _stop_sidecar()
        stdout_thread.join(timeout=_DRAIN_JOIN_SECONDS)
        stderr_thread.join(timeout=_DRAIN_JOIN_SECONDS)
    return return_code, timed_out, None
