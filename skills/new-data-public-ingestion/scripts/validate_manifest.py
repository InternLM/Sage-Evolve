#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manifest_utils import validate_manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="Manifest JSON files")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    failed = False
    for raw in args.paths:
        path = Path(raw)
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            errors = validate_manifest(manifest)
        except Exception as exc:
            errors = [f"{type(exc).__name__}: {exc}"]
        if errors:
            failed = True
            print(json.dumps({"path": str(path), "ok": False, "errors": errors}, ensure_ascii=False))
        else:
            print(json.dumps({"path": str(path), "ok": True, "artifact_type": manifest.get("artifact_type")}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
