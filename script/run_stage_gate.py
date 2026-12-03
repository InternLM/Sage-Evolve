#!/usr/bin/env python3
"""Plan or progressively execute one real pipeline gate through a target Stage."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.config import ConfigError, load_config  # noqa: E402
from src.core.stages import STAGE_BY_ID  # noqa: E402
from src.execution.engine import PipelineEngine  # noqa: E402

from stage_preflight import stage_report  # noqa: E402


EXTERNAL_SUBMIT_STAGES = {
    "sft_runner",
    "self_eval_runner",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the progressive gate command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--until", required=True, choices=tuple(STAGE_BY_ID))
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the pipeline after planning and preflight; default is read-only",
    )
    parser.add_argument(
        "--allow-external-submit",
        action="store_true",
        help="Explicitly authorize enabled deployment/training/evaluation submission stages in the selected plan",
    )
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--max-wait-cycles", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-blocked", action="store_true")
    parser.add_argument("--report", type=Path, help="Optional gate-plan JSON path")
    return parser


def write_report(path: Path | None, report: dict[str, Any]) -> None:
    """Print the gate plan and optionally preserve the same JSON on disk."""
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path:
        target = path.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def main(argv: list[str] | None = None) -> int:
    """Preflight the selected prefix and optionally delegate execution to the CLI."""
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        engine = PipelineEngine(config)
        plan = engine.plan(until_stage=args.until)
    except (ConfigError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2

    reports = [stage_report(config, STAGE_BY_ID[stage_id]) for stage_id in plan]
    blocked = [item["stage_id"] for item in reports if item["status"] == "blocked"]
    external_submit_stages = [
        stage_id for stage_id in plan if stage_id in EXTERNAL_SUBMIT_STAGES
    ]
    report = {
        "schema_version": "1.0",
        "config": str(config.path),
        "target_stage": args.until,
        "plan": plan,
        "blocked_stages": blocked,
        "external_submit_stages": external_submit_stages,
        "execution_requested": args.execute,
        "external_submit_authorized": args.allow_external_submit,
        "status": "blocked" if blocked else "ready",
        "stages": reports,
    }
    write_report(args.report, report)
    if not args.execute:
        return 0
    if blocked:
        print(
            f"refusing execution; static preflight is blocked for: {', '.join(blocked)}",
            file=sys.stderr,
        )
        return 2
    if external_submit_stages and not args.allow_external_submit:
        print(
            "refusing execution; selected plan can submit external resources at: "
            + ", ".join(external_submit_stages)
            + ". Inspect each dry-run and add --allow-external-submit only after approval.",
            file=sys.stderr,
        )
        return 2

    command = [
        sys.executable,
        "-m",
        "src",
        "run",
        "--config",
        str(config.path),
        "--until",
        args.until,
        "--poll-seconds",
        str(args.poll_seconds),
    ]
    if args.watch:
        command.append("--watch")
    if args.max_wait_cycles is not None:
        command.extend(["--max-wait-cycles", str(args.max_wait_cycles)])
    if args.retry_failed:
        command.append("--retry-failed")
    if args.retry_blocked:
        command.append("--retry-blocked")
    return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
