#!/usr/bin/env python3
"""PDP DiskMQ-style dynamic work distribution for JSONL evaluation rows.

This is a dependency-free adaptation of PDP's ``DiskMQSampler`` algorithm:
workers claim monotonically increasing index batches from a disk cursor while
holding an advisory file lock.  Keeping the small adapter local avoids pulling
PDP's model/runtime dependency stack into the self-evaluation runner.
"""

from __future__ import annotations

import fcntl
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterator


class DiskMQSampler:
    """Dynamically claim index batches using PDP's disk message-queue design."""

    def __init__(self, total_size: int, batch_size: int, cache_path: Path):
        self.total_size = total_size
        self.batch_size = batch_size
        self.cache_path = cache_path

    def __iter__(self) -> Iterator[list[int]]:
        while True:
            with self.cache_path.open("r+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    raw_cursor = handle.read().strip()
                    cursor = int(raw_cursor)
                    if cursor >= self.total_size:
                        return
                    new_cursor = min(cursor + self.batch_size, self.total_size)
                    handle.seek(0)
                    handle.write(str(new_cursor))
                    handle.truncate()
                    handle.flush()
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            yield list(range(cursor, new_cursor))


def _write_result(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _worker(
    rows: list[dict[str, Any]],
    *,
    cache_path: Path,
    result_dir: Path,
    batch_size: int,
    max_workers: int,
    operation: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    sampler = DiskMQSampler(len(rows), batch_size, cache_path)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for indexes in sampler:
            pending = {pool.submit(operation, rows[index]): index for index in indexes}
            for future in as_completed(pending):
                index = pending[future]
                _write_result(result_dir / f"{index}.json", future.result())


def parallel_map(
    rows: list[dict[str, Any]],
    *,
    work_dir: Path,
    num_processes: int,
    batch_size: int,
    max_workers: int,
    operation: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run ``operation`` with PDP-style dynamic distribution and stable output."""

    if not rows:
        return []
    work_dir.mkdir(parents=True, exist_ok=False)
    result_dir = work_dir / "results"
    result_dir.mkdir()
    cache_path = work_dir / ".cache"
    cache_path.write_text("0", encoding="utf-8")

    process_count = min(num_processes, len(rows))
    if process_count == 1:
        _worker(
            rows,
            cache_path=cache_path,
            result_dir=result_dir,
            batch_size=batch_size,
            max_workers=max_workers,
            operation=operation,
        )
    else:
        context = multiprocessing.get_context("fork")
        processes = [
            context.Process(
                target=_worker,
                kwargs={
                    "rows": rows,
                    "cache_path": cache_path,
                    "result_dir": result_dir,
                    "batch_size": batch_size,
                    "max_workers": max_workers,
                    "operation": operation,
                },
                name=f"pdp-disk-mq-{rank}",
            )
            for rank in range(process_count)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        failures = [
            f"{process.name}={process.exitcode}"
            for process in processes
            if process.exitcode != 0
        ]
        if failures:
            raise RuntimeError("PDP workers failed: " + ", ".join(failures))

    missing = [
        index
        for index in range(len(rows))
        if not (result_dir / f"{index}.json").is_file()
    ]
    if missing:
        preview = ", ".join(str(index) for index in missing[:10])
        raise RuntimeError(f"PDP distribution produced no result for indexes: {preview}")
    return [
        json.loads((result_dir / f"{index}.json").read_text(encoding="utf-8"))
        for index in range(len(rows))
    ]
