#!/usr/bin/env python3
"""Unified entry point that turns a single target into a self-eval rollout.json.

The target auto-routes by type:

* **Model name** (e.g. ``Qwen/Qwen2.5-7B-Instruct``, ``gpt-4o``): writes a
  ``mode: "api"`` rollout.json pointing at the configured OpenAI-compatible
  chat-completions URL. No local deployment happens.
* **Weight path** (an absolute checkpoint dir, e.g.
  ``/path/to/my-sft-exp/20260910/hf-679``): launches a local OpenAI-compatible
  vLLM or SGLang server via ``skills/rollout-model-deployer/scripts/`` and
  writes a ``mode: "deployment"`` rollout.json pointing at that server.

Deployment and evaluation stay decoupled: pass ``--wait`` to poll until the
server is ready, or run ``self_eval.py`` later. Credentials are never written
into the generated rollout.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
from pathlib import Path, PurePosixPath
from typing import Any

# Reuse the deployment bridge's validated primitives (same directory).
import rollout_from_deployment as bridge

# Default OpenAI-compatible endpoint for named models (override via --api-base
# or EVAL_API_BASE). Credentials are resolved by self_eval.py from secrets.json
# (api_key_config: "shared_eval") and are never written into rollout.json.
DEFAULT_API_BASE = os.environ.get(
    "EVAL_API_BASE", "https://api.openai.com/v1/chat/completions"
)

# Deploy launchers relative to this file: skills/oss-eval-runner/scripts/ ->
# skills/rollout-model-deployer/scripts/start_<backend>_server.sh
DEPLOYER_SCRIPTS_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "rollout-model-deployer"
    / "scripts"
)
DEPLOY_SCRIPTS = {
    "vllm": DEPLOYER_SCRIPTS_DIR / "start_vllm_server.sh",
    "sglang": DEPLOYER_SCRIPTS_DIR / "start_sglang_server.sh",
}

# Trailing path segments that are not the experiment directory itself.
_CKPT_RE = re.compile(r"^(hf|iter|checkpoint|global_step|step|epoch)[-_]?\d+$", re.I)
_TS_RE = re.compile(r"^\d{8,}$")


def die(message: str) -> "NoReturn":  # type: ignore[valid-type]
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def looks_like_weight_path(target: str) -> bool:
    """A weight path is an absolute path, an explicitly relative path, or one
    that already exists on disk. Named models (e.g. ``gpt-4o`` or HF-style
    ``Qwen/Qwen2.5-7B``) are neither absolute nor present, so they route to the
    configured OpenAI-compatible API."""
    if os.path.isabs(target):
        return True
    if target.startswith(("./", "../", "~")):
        return True
    return Path(target).exists()


def derive_deploy_name(target: str) -> str:
    """Experiment directory name: the last path segment after dropping trailing
    timestamp (``20260910064923``) and checkpoint (``hf-679``) segments."""
    parts = [p for p in PurePosixPath(target).parts if p not in ("/", "")]
    if not parts:
        die(f"cannot derive a deploy name from {target!r}")
    while len(parts) > 1 and (_CKPT_RE.match(parts[-1]) or _TS_RE.match(parts[-1])):
        parts.pop()
    name = parts[-1]
    if _CKPT_RE.match(name) or _TS_RE.match(name):
        die(
            f"derived deploy name {name!r} still looks like a timestamp/checkpoint; "
            "pass --deploy-name explicitly"
        )
    return name


def write_api_rollout(output: Path, api_base: str, model: str, force: bool) -> None:
    if output.exists() and not force:
        die(f"refusing to overwrite existing {output}; choose a new path or pass --force")
    config = {
        "schema_version": "1.0",
        "mode": "api",
        "api": {"api_base": api_base, "model": model},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)


def submit_deploy(
    model_path: str,
    deploy_name: str,
    *,
    backend: str,
    host: str,
    port: int,
    run_dir: Path | None,
    dry_run: bool,
) -> None:
    deploy_script = DEPLOY_SCRIPTS[backend]
    if not deploy_script.is_file():
        die(f"deploy script not found: {deploy_script}")
    env = dict(os.environ)
    env["DEPLOY_MODEL_NAME"] = deploy_name
    env["DEPLOY_MODEL_PATH"] = model_path
    env["HOST"] = host
    env["PORT"] = str(port)
    if run_dir is not None:
        env["RUN_DIR"] = str(run_dir)
    if dry_run:
        env["DRY_RUN"] = "1"
    result = subprocess.run(
        ["bash", str(deploy_script)],
        env=env,
        stdout=subprocess.PIPE if dry_run else None,
        text=True,
    )
    if result.returncode != 0:
        die(f"deploy script exited with status {result.returncode}")
    if dry_run and result.stdout:
        print(result.stdout, end="")


def wait_ready(api_base: str, model: str, timeout: float, interval: float) -> None:
    deadline = time.monotonic() + timeout
    url = bridge.models_url(api_base)
    last = ""
    while True:
        try:
            bridge.probe_model(api_base, model, min(interval, 30.0))
            return
        except SystemExit as exc:  # probe_model raises SystemExit(2) on absence
            last = str(exc)
        if time.monotonic() >= deadline:
            die(f"model {model!r} not registered at {url} within {timeout:.0f}s")
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-route a model name or weight path into a self-eval rollout.json."
    )
    parser.add_argument(
        "target",
        help="A served model name (-> API endpoint) or a checkpoint path (-> local server)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination rollout.json")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output")
    parser.add_argument(
        "--as",
        dest="as_kind",
        choices=["name", "path"],
        help="Force routing instead of auto-detecting from the target",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help=f"Override the API endpoint for a model name (default: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--deploy-name",
        default=None,
        help="Override the derived deploy/served name for a weight path",
    )
    parser.add_argument(
        "--backend",
        choices=["vllm", "sglang"],
        default="vllm",
        help="Local serving backend for a weight path (default: vllm)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for a local deployment (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for a local deployment (default: 8000)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Directory for local server.pid, server.log, and server.json",
    )
    parser.add_argument(
        "--proxy-url",
        default=None,
        help="Override the OpenAI-compatible base URL for a deployed model (default: http://<host>:<port>/v1)",
    )
    parser.add_argument(
        "--no-deploy",
        action="store_true",
        help="For a weight path, do not submit the deploy job (just derive + write rollout)",
    )
    parser.add_argument(
        "--dry-run-deploy",
        action="store_true",
        help="For a weight path, print the deploy payload without submitting",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="After deploying, poll the proxy until the model registers",
    )
    parser.add_argument("--wait-timeout", type=float, default=1800.0)
    parser.add_argument("--wait-interval", type=float, default=20.0)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="For a model name, GET {api_base}/models and require the model present",
    )
    parser.add_argument("--probe-timeout", type=float, default=30.0)
    args = parser.parse_args()

    kind = args.as_kind or ("path" if looks_like_weight_path(args.target) else "name")

    if kind == "name":
        if args.deploy_name or args.no_deploy or args.dry_run_deploy or args.wait:
            die("deploy-related options are only valid for a weight path")
        model = bridge.require_nonempty_string(args.target, "model name")
        api_base = bridge.normalize_api_base(args.api_base or DEFAULT_API_BASE, "--api-base")
        if args.probe:
            bridge.probe_model(api_base, model, args.probe_timeout)
        write_api_rollout(args.output, api_base, model, args.force)
        print(
            json.dumps(
                {"routed": "name", "output": str(args.output), "mode": "api",
                 "api_base": api_base, "model": model},
                ensure_ascii=False,
            )
        )
        return

    # kind == "path"
    if args.api_base is not None:
        die("--api-base is only valid for a model name; use --proxy-url for a deployment")
    model_path = args.target
    deploy_name = args.deploy_name or derive_deploy_name(model_path)
    default_url = f"http://{args.host}:{args.port}/v1"
    proxy_url = bridge.normalize_api_base(
        args.proxy_url or default_url, "--proxy-url"
    )

    if not (args.no_deploy or args.dry_run_deploy):
        submit_deploy(
            model_path,
            deploy_name,
            backend=args.backend,
            host=args.host,
            port=args.port,
            run_dir=args.run_dir,
            dry_run=False,
        )
    elif args.dry_run_deploy:
        submit_deploy(
            model_path,
            deploy_name,
            backend=args.backend,
            host=args.host,
            port=args.port,
            run_dir=args.run_dir,
            dry_run=True,
        )

    if args.wait:
        if args.no_deploy or args.dry_run_deploy:
            die("--wait requires an actual deployment (drop --no-deploy/--dry-run-deploy)")
        wait_ready(proxy_url, deploy_name, args.wait_timeout, args.wait_interval)

    bridge.write_rollout(args.output, proxy_url, deploy_name, args.force)
    print(
        json.dumps(
            {"routed": "path", "output": str(args.output), "mode": "deployment",
             "api_base": proxy_url, "model": deploy_name, "model_path": model_path,
             "deployed": not (args.no_deploy or args.dry_run_deploy)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
