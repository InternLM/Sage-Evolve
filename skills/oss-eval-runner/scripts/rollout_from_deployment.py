#!/usr/bin/env python3
"""Generate a oss-eval-runner rollout.json from a deployed local vLLM/SGLang model.

Deployment and evaluation are intentionally separate. A model is first launched
with rollout-model-deployer (``start_vllm_server.sh`` or ``start_sglang_server.sh``)
to expose a local OpenAI-compatible endpoint. This bridge turns that outcome into
the immutable ``rollout.json`` that ``self_eval.py`` consumes.

Two input forms:

* ``--model NAME [--api-base URL]``: the model is already served at ``api-base``
  (defaults to ``http://127.0.0.1:8000/v1``).
* ``--registration-file PATH``: read a deployer ``server.json`` (or legacy
  ``registration.json``) and reuse its ``api_base`` and ``model_name`` after
  checking ``status``.

The generated config always uses ``mode: "deployment"``. Credentials are never
written into it; the runner resolves credentials from shared.json or env vars.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Default local OpenAI-compatible vLLM / SGLang endpoint.
DEFAULT_PROXY_URL = "http://127.0.0.1:8000/v1"
READY_STATUSES = {"registered", "ready"}


def die(message: str) -> "NoReturn":  # type: ignore[valid-type]
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def normalize_api_base(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        die(f"{label} must be a non-empty string")
    url = value.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        die(f"{label} must be an absolute http(s) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        die(f"{label} must not contain credentials, query, or fragment")
    return url


def require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        die(f"{label} must be a non-empty string")
    return value.strip()


def models_url(api_base: str) -> str:
    suffix = "/chat/completions"
    root = api_base[: -len(suffix)] if api_base.endswith(suffix) else api_base
    return f"{root.rstrip('/')}/models"


def probe_model(api_base: str, model: str, timeout: float) -> None:
    url = models_url(api_base)
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - report any probe failure verbatim
        die(f"model discovery failed for {url}: {exc}")
    entries = body.get("data") if isinstance(body, dict) else None
    ids = {
        entry.get("id")
        for entry in (entries or [])
        if isinstance(entry, dict)
    }
    if model not in ids:
        die(f"model {model!r} is absent from {url}; available: {sorted(i for i in ids if i)}")


def resolve_from_registration(path: Path) -> tuple[str, str]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        die(f"cannot read registration file {path}: {exc}")
    if not isinstance(record, dict):
        die("registration file must contain a JSON object")
    status = record.get("status")
    if status not in READY_STATUSES:
        die(
            f"registration status is {status!r}; expected one of "
            f"{sorted(READY_STATUSES)} before evaluation"
        )
    api_base = normalize_api_base(
        record.get("api_base") or record.get("proxy_url"),
        "registration.api_base",
    )
    model = record.get("model_name") or record.get("routed_model_id")
    model = require_nonempty_string(model, "registration.model_name")
    return api_base, model


def write_rollout(output: Path, api_base: str, model: str, force: bool) -> None:
    if output.exists() and not force:
        die(f"refusing to overwrite existing {output}; choose a new path or pass --force")
    config = {
        "schema_version": "1.0",
        "mode": "deployment",
        "deployment": {"api_base": api_base, "model": model},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a oss-eval-runner deployment rollout.json from a "
        "routed model or a deployer registration record."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Served model id already in the routed proxy")
    source.add_argument(
        "--registration-file",
        type=Path,
        help="sglang deployer registration.json to read proxy_url + routed_model_id from",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help=f"Routed proxy base for --model (default: {DEFAULT_PROXY_URL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination rollout.json path (immutable; refuses overwrite unless --force)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="GET {api_base}/models and require the model to be present before writing",
    )
    parser.add_argument("--probe-timeout", type=float, default=30.0)
    args = parser.parse_args()

    if args.registration_file is not None:
        if args.api_base is not None:
            die("--api-base is only valid with --model, not --registration-file")
        api_base, model = resolve_from_registration(args.registration_file)
    else:
        model = require_nonempty_string(args.model, "--model")
        api_base = normalize_api_base(args.api_base or DEFAULT_PROXY_URL, "--api-base")

    if args.probe:
        probe_model(api_base, model, args.probe_timeout)

    write_rollout(args.output, api_base, model, args.force)
    print(
        json.dumps(
            {"output": str(args.output), "mode": "deployment", "api_base": api_base, "model": model},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
