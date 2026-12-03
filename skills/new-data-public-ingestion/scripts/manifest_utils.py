from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MANIFEST_VERSION = "1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(path: str | Path, role: str, base_dir: str | Path | None = None) -> dict[str, Any]:
    p = Path(path)
    entry_path = p
    if base_dir is not None:
        try:
            entry_path = p.resolve().relative_to(Path(base_dir).resolve())
        except ValueError:
            entry_path = p
    entry: dict[str, Any] = {"path": entry_path.as_posix(), "role": role}
    if p.exists() and p.is_file():
        entry["size_bytes"] = p.stat().st_size
        entry["sha256"] = sha256_file(p)
    return entry


def url_entry(url: str, role: str) -> dict[str, Any]:
    return {"url": url, "role": role}


def make_manifest(
    *,
    artifact_type: str,
    script: str,
    source: dict[str, Any] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    risks: list[dict[str, Any]] | None = None,
    notes: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "artifact_type": artifact_type,
        "created_at": utc_now(),
        "created_by": {"script": script, "script_version": "1.0"},
        "run": {"cwd": str(Path.cwd().resolve())},
        "source": source or {},
        "inputs": inputs or [],
        "outputs": outputs or [],
        "metrics": metrics or {},
        "policy": policy or {},
        "risks": risks or [],
        "notes": notes or [],
    }
    if details:
        manifest["details"] = details
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = ["manifest_version", "artifact_type", "created_at", "created_by", "run", "source", "inputs", "outputs", "metrics"]
    for key in required:
        if key not in manifest:
            errors.append(f"missing required key: {key}")
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        errors.append(f"unsupported manifest_version: {manifest.get('manifest_version')}")
    if not isinstance(manifest.get("inputs", []), list):
        errors.append("inputs must be a list")
    if not isinstance(manifest.get("outputs", []), list):
        errors.append("outputs must be a list")
    if not isinstance(manifest.get("metrics", {}), dict):
        errors.append("metrics must be a dict")
    return errors


def write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("invalid manifest: " + "; ".join(errors))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def env_present(keys: list[str]) -> dict[str, bool]:
    return {key: bool(os.environ.get(key)) for key in keys}
