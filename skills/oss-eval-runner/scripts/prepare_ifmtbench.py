#!/usr/bin/env python3
"""Combine official IFMTBench JSONL splits into one runner input snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REQUIRED = {"input", "output", "class", "md5", "origin_text"}


def runner_id(row: dict[str, object]) -> str:
    """Use the same identity as the official response loader.

    The official files reuse ``md5`` for different instruction languages.
    ``(md5, instruction_lang)`` is unique, while the original md5 is retained
    unchanged for interoperability with official model-output files.
    """
    md5 = row["md5"]
    language = row.get("instruction_lang", "")
    if not isinstance(md5, str) or not md5:
        raise ValueError("md5 must be a non-empty string")
    if not isinstance(language, str):
        raise ValueError("instruction_lang must be a string when present")
    return f"{md5}::{language}"


def prepare(inputs: list[Path], output: Path) -> dict[str, object]:
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    count = 0
    with output.open("w", encoding="utf-8") as out:
        for source in inputs:
            with source.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or not REQUIRED <= set(row):
                        raise ValueError(f"{source}:{line_number}: missing required IFMTBench fields")
                    item_id = runner_id(row)
                    if item_id in seen:
                        raise ValueError(
                            f"{source}:{line_number}: duplicate (md5, instruction_lang)"
                        )
                    seen.add(item_id)
                    prepared_row = dict(row)
                    prepared_row["_runner_id"] = item_id
                    out.write(json.dumps(prepared_row, ensure_ascii=False) + "\n")
                    count += 1
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return {"output": str(output), "rows": count, "sha256": digest}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in args.input:
        if not path.is_file():
            raise SystemExit(f"input is not a file: {path}")
    print(json.dumps(prepare(args.input, args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
