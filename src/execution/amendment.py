"""Allowlisted campaign config amendment validation and safe merging."""

from __future__ import annotations

import copy
import json
from typing import Any

from src.core.config import ConfigError, validate_pipeline_block
from src.core.redaction import find_secret_config_keys, find_secret_config_values
from src.core.stages import STAGE_BY_ID

__all__ = [
    "AmendmentError",
    "validate_amendment_patch",
    "enforce_whitelist_and_merge",
]


class AmendmentError(ValueError):
    pass


_ALLOWED_PIPELINE_KEYS = {"enabled_stages", "primary_eval_stage"}


def _collect_leaf_paths(value: Any, prefix: str) -> list[str]:

    if isinstance(value, dict) and value:
        paths: list[str] = []
        for key, sub in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            paths.extend(_collect_leaf_paths(sub, child))
        return paths
    return [prefix]


def _is_allowed_path(path: str) -> bool:

    parts = path.split(".")
    if parts[0] == "pipeline":
        return len(parts) >= 2 and parts[1] in _ALLOWED_PIPELINE_KEYS
    if parts[0] == "stages":
        return (
            len(parts) == 3
            and parts[1] in STAGE_BY_ID
            and parts[2] == "instructions"
        )
    return False


def validate_amendment_patch(patch: Any) -> list[str]:

    if patch is None:
        return []
    if not isinstance(patch, dict):
        raise AmendmentError("amendment patch must be an object")
    if not patch:
        return []

    secret_keys = find_secret_config_keys(patch)
    if secret_keys:
        raise AmendmentError(
            "credential-like keys are forbidden in amendment patch: " + ", ".join(secret_keys)
        )
    secret_values = find_secret_config_values(patch)
    if secret_values:
        raise AmendmentError(
            "credential-like values are forbidden in amendment patch: " + ", ".join(secret_values)
        )

    leaf_paths = _collect_leaf_paths(patch, "")
    offending = sorted({p for p in leaf_paths if not _is_allowed_path(p)})
    if offending:
        raise AmendmentError(
            "amendment patch touches fields outside the safe whitelist "
            "(pipeline.enabled_stages, pipeline.primary_eval_stage, stages.<id>.instructions): "
            + ", ".join(offending)
        )
    return leaf_paths


def _deep_merge(dst: Any, src: Any, prefix: str) -> Any:

    if isinstance(src, dict) and isinstance(dst, dict):
        for key, src_val in src.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            dst[key] = _deep_merge(dst.get(key), src_val, path)
        return dst
    return copy.deepcopy(src)


_MISSING = object()


def _dotted_get(obj: Any, path: str) -> Any:

    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def _leaf_changed(before: dict[str, Any], after: dict[str, Any], leaf: str) -> bool:

    b = _dotted_get(before, leaf)
    a = _dotted_get(after, leaf)
    b = None if b is _MISSING else b
    a = None if a is _MISSING else a
    return json.dumps(b, sort_keys=True, ensure_ascii=False) != json.dumps(
        a, sort_keys=True, ensure_ascii=False
    )


def enforce_whitelist_and_merge(
    raw: dict[str, Any], patch: Any
) -> tuple[dict[str, Any], list[str]]:

    leaf_paths = validate_amendment_patch(patch)
    merged = copy.deepcopy(raw)
    if not patch:
        return merged, []

    _deep_merge(merged, patch, "")

    changed = sorted(
        {leaf for leaf in leaf_paths if _leaf_changed(raw, merged, leaf)}
    )

    pipeline = merged.get("pipeline", {})
    try:
        validate_pipeline_block(pipeline)
    except ConfigError as exc:
        raise AmendmentError(f"amended pipeline block is invalid: {exc}") from exc

    return merged, changed
