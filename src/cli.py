"""Command-line entrypoint for the Sage Evolve pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

from src import __version__
from src.core.config import ConfigError, load_config
from src.core.stages import CROSS_ITERATION_EDGES, STAGES
from src.core.state import StateStore
from src.execution.engine import PipelineEngine, doctor, provision_skills
from src.execution.iteration import iteration_number, materialize_next_config
from src.interaction import expert_interrupt
from src.monitoring import operator_log


EXIT_CODES = {
    "succeeded": 0,
    "pending": 10,
    "waiting": 20,
    "blocked": 30,
    "failed": 40,
    "halted_by_expert": 50,
}


def _print_json(value: Any) -> None:

    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _load(path: str):

    try:
        return load_config(path)
    except (ConfigError, OSError) as exc:
        raise SystemExit(f"configuration error: {exc}") from exc


def command_graph(args: argparse.Namespace) -> int:

    config = _load(args.config)
    enabled = set(config.enabled_stages)
    for stage in STAGES:
        marker = "enabled" if stage.stage_id in enabled else "disabled"
        dependencies = ", ".join(stage.dependencies) or "root"
        skills = ", ".join(f"${name}" for name in stage.skills)
        print(f"{stage.stage_id:24} [{marker:8}] <- {dependencies}; {skills}")
    for source, destination, handoff in CROSS_ITERATION_EDGES:
        print(f"{source} -> next:{destination} via {handoff}")
    return 0


def command_doctor(args: argparse.Namespace) -> int:

    config = _load(args.config)
    result = doctor(config)
    _print_json(result)
    return 0 if result["ok"] else 1


def command_install(args: argparse.Namespace) -> int:

    config = _load(args.config)
    installed = provision_skills(config)
    _print_json({"installed": [str(path) for path in installed]})
    return 0


def command_status(args: argparse.Namespace) -> int:

    config = _load(args.config)
    store = StateStore(config)
    if not store.path.exists():
        _print_json({"status": "not_started", "state_path": str(store.path)})
        return 10
    state = store.load_or_create()
    engine = PipelineEngine(config)
    _print_json(
        {
            "status": engine.overall_status(state),
            "campaign_id": config.campaign_id,
            "iteration_id": config.iteration_id,
            "state_path": str(store.path),
            "stages": {
                stage_id: {
                    "status": value["status"],
                    "attempts": value["attempts"],
                    "summary": value.get("summary", ""),
                }
                for stage_id, value in state["stages"].items()
            },
        }
    )
    return EXIT_CODES.get(engine.overall_status(state), 1)


def _apply_supervisor_overrides(config, args: argparse.Namespace) -> None:

    allow_resubmit = getattr(args, "supervisor_allow_resubmit", False)
    if getattr(args, "supervisor", False) or allow_resubmit:
        config.supervisor["enabled"] = True
    if allow_resubmit:
        config.supervisor["allow_external_resubmit"] = True


def _read_lock_pid(lock_path: Path) -> int | None:

    try:
        text = lock_path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"pid=(\d+)", text)
    return int(match.group(1)) if match else None


def _pid_alive(pid: int) -> bool:

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def command_expert_note(args: argparse.Namespace) -> int:

    config = _load(args.config)
    try:
        inbox_record = expert_interrupt.build_inbox_record(
            message=args.message,
            target_skills=list(args.skill or []),
            conversation_context=list(args.context or []),
            requested_action=args.action,
            author=args.author or "",
            rollback_to=getattr(args, "rollback_to", None),
        )
    except ValueError as exc:
        raise SystemExit(f"invalid expert note: {exc}") from exc

    inbox_path = expert_interrupt.write_inbox_record(config, inbox_record)
    lock_path = config.iteration_root / ".pipeline" / "run.lock"
    pid = _read_lock_pid(lock_path)
    live = pid is not None and _pid_alive(pid)
    marker_pid = expert_interrupt.read_support_marker_pid(config)
    signal_safe = live and marker_pid == pid

    if live and signal_safe:
        try:
            os.kill(pid, signal.SIGUSR1)
        except OSError as exc:
            live = False
            signal_error: str | None = str(exc)
        else:
            signal_error = None
        _print_json(
            {
                "status": "signalled" if live else "inbox_written_signal_failed",
                "inbox_id": inbox_record["id"],
                "inbox_path": str(inbox_path),
                "target_pid": pid,
                "requested_action": args.action,
                "note": (
                    (
                        "engine will abort the running attempt mid-flight if the "
                        "target stage is in progress, else act at the next stage "
                        "boundary"
                        if args.action == "abort"
                        else "engine will drain and act at the next stage boundary"
                    )
                    if live
                    else f"signal failed: {signal_error}; guidance is queued in the inbox"
                ),
            }
        )
        return 0

    if live and not signal_safe:
        _print_json(
            {
                "status": "inbox_queued_process_unsupported",
                "inbox_id": inbox_record["id"],
                "inbox_path": str(inbox_path),
                "target_pid": pid,
                "requested_action": args.action,
                "note": (
                    "the live pipeline process predates expert-interrupt support "
                    "(no SIGUSR1 handler); NOT signalling to avoid terminating it. "
                    "Guidance is queued and will be drained by the next run that "
                    "supports it. To act now, stop that process and resume."
                ),
            }
        )
        return 0

    try:
        state = StateStore(config).load_or_create()
    except RuntimeError:
        state = None
    if state is not None:
        upcoming = expert_interrupt.current_stage_id(config, state)
        reset_stages: list[str] = []
        action_taken = "logged_no_live_process"
        log_path = expert_interrupt.guidance_log_path(config)
        if args.action == "rollback":
            reset_stages = expert_interrupt.apply_rollback(
                config, state, inbox_record, log_path
            )
            action_taken = "rolled_back_no_live_process"
        guidance = expert_interrupt.build_guidance_record(
            config,
            state,
            inbox_record,
            upcoming_stage_id=upcoming,
            action_taken=action_taken,
            reset_stages=reset_stages,
        )
        log_path = expert_interrupt.append_guidance_log(config, guidance)
        if reset_stages:
            StateStore(config).save(state)
        try:
            inbox_path.unlink()
        except OSError:
            pass
        _print_json(
            {
                "status": action_taken,
                "inbox_id": inbox_record["id"],
                "guidance_log": str(log_path),
                "requested_action": args.action,
                "reset_stages": reset_stages,
            }
        )
    else:
        _print_json(
            {
                "status": "inbox_written_no_state",
                "inbox_id": inbox_record["id"],
                "inbox_path": str(inbox_path),
                "note": "no readable state.json; guidance queued in the inbox for the next run",
            }
        )
    return 0


def command_run(args: argparse.Namespace) -> int:

    config = _load(args.config)
    _apply_supervisor_overrides(config, args)
    if args.poll_seconds < 1:
        raise RuntimeError("--poll-seconds must be positive")
    if args.max_wait_cycles is not None and args.max_wait_cycles < 1:
        raise RuntimeError("--max-wait-cycles must be positive")
    if args.auto_advance and (args.stage or args.until):
        raise RuntimeError("--auto-advance requires a complete unselected pipeline run")
    if args.auto_advance and args.max_iterations is None:
        raise RuntimeError("--auto-advance requires --max-iterations")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise RuntimeError("--max-iterations must be positive")
    engine = PipelineEngine(config)
    if args.dry_run:
        _print_json(
            {
                "campaign_root": str(config.campaign_root),
                "iteration_root": str(config.iteration_root),
                "stages": engine.plan(args.stage, args.until),
            }
        )
        return 0

    wait_cycles = 0
    while True:
        status, state = engine.run(
            stage_id=args.stage,
            until_stage=args.until,
            retry_failed=args.retry_failed,
            retry_blocked=args.retry_blocked,
            retry_stage=args.retry_stage,
        )
        current_stage = next(
            (
                stage_id
                for stage_id in config.enabled_stages
                if state["stages"][stage_id]["status"] not in {"succeeded", "skipped"}
            ),
            None,
        )
        _print_json(
            {
                "status": status,
                "current_stage": current_stage,
                "state_path": str(engine.store.path),
            }
        )
        if status == "succeeded" and args.auto_advance:
            if iteration_number(config.iteration_id) >= args.max_iterations:
                _print_json(
                    {
                        "status": "iteration_limit_reached",
                        "completed_iteration": config.iteration_id,
                        "max_iterations": args.max_iterations,
                    }
                )
                return EXIT_CODES["succeeded"]
            next_path = materialize_next_config(
                config,
                state,
                max_iterations=args.max_iterations,
                skills_root=config.skills_root,
            )
            if next_path is None:
                raise RuntimeError("next iteration unexpectedly exceeded the configured limit")
            previous_id = config.iteration_id
            config = load_config(next_path)
            _apply_supervisor_overrides(config, args)
            engine = PipelineEngine(config)
            wait_cycles = 0
            _print_json(
                {
                    "status": "advanced",
                    "completed_iteration": previous_id,
                    "next_iteration": config.iteration_id,
                    "next_config": str(next_path),
                }
            )
            continue
        if status != "waiting" or not args.watch:
            return EXIT_CODES.get(status, 1)
        wait_cycles += 1
        if args.max_wait_cycles is not None and wait_cycles >= args.max_wait_cycles:
            return EXIT_CODES["waiting"]
        time.sleep(args.poll_seconds)


def command_capture_session(args: argparse.Namespace) -> int:

    config = _load(args.config)
    session_id = args.session

    destination = operator_log.snapshot_operator_transcript(config, session_id)
    if destination is None:
        _print_json(
            {
                "status": "no_transcript",
                "session_id": session_id,
                "detail": (
                    "no transcript found for this session under ~/.claude/projects; "
                    "nothing captured (run this from the operator session, same host/user)"
                ),
            }
        )
        return 0
    _print_json(
        {
            "status": "captured",
            "session_id": session_id,
            "path": str(destination),
            "bytes": destination.stat().st_size,
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="sage-evolve", description="Run the resumable training self-evolution agent pipeline."
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, handler, help_text in (
        ("graph", command_graph, "Show the canonical stage graph"),
        ("doctor", command_doctor, "Validate Codex, skills, and required environment"),
        ("install-skills", command_install, "Link required skills into the campaign"),
        ("status", command_status, "Show persistent pipeline status"),
    ):
        subparser = subparsers.add_parser(name, help=help_text)
        subparser.add_argument("--config", required=True, type=Path)
        subparser.set_defaults(handler=handler)

    run = subparsers.add_parser("run", help="Run or resume pipeline stages")
    run.add_argument("--config", required=True, type=Path)
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--stage", help="Run one stage and its enabled dependencies")
    selection.add_argument("--until", help="Stop after this stage")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--retry-blocked", action="store_true")
    run.add_argument(
        "--retry-stage",
        help="Recover only this failed or blocked stage instead of all of them",
    )
    run.add_argument("--watch", action="store_true", help="Resume waiting stages in a polling loop")
    run.add_argument("--poll-seconds", type=int, default=300)
    run.add_argument("--max-wait-cycles", type=int)
    run.add_argument(
        "--supervisor",
        action="store_true",
        help="Enable the supervisor agent to diagnose failed/blocked stages and decide retry/skip/stop",
    )
    run.add_argument(
        "--supervisor-allow-resubmit",
        action="store_true",
        help=(
            "Grant the supervisor authority to resubmit expensive external jobs "
            "(sft_runner/self_eval_runner). Implies --supervisor; the single dangerous switch."
        ),
    )
    run.add_argument(
        "--auto-advance",
        action="store_true",
        help="After success, materialize and run the next iteration",
    )
    run.add_argument("--max-iterations", type=int)
    run.set_defaults(handler=command_run)

    expert = subparsers.add_parser(
        "expert-note",
        help="Record a mid-run expert interrupt and signal the live pipeline to halt at the next stage boundary",
    )
    expert.add_argument(
        "--config",
        required=True,
        help="Path to the campaign/iteration config.",
    )
    expert.add_argument(
        "--message",
        required=True,
        help="The expert's verbatim mid-run guidance",
    )
    expert.add_argument(
        "--skill",
        action="append",
        help="Target skill this guidance concerns (repeatable)",
    )
    expert.add_argument(
        "--context",
        action="append",
        help="A prior conversational turn/quote giving context (repeatable)",
    )
    expert.add_argument(
        "--action",
        choices=("note", "stop", "rollback", "abort"),
        default="stop",
        help=(
            "note: log only, keep running; "
            "stop: halt at the next stage boundary; "
            "rollback: reset --rollback-to stage + its downstream to pending, "
            "inject the correction into the re-run, and halt for restart; "
            "abort: like rollback but immediately kill the running attempt of "
            "--rollback-to (if that stage is mid-flight) instead of waiting for "
            "the next boundary"
        ),
    )
    expert.add_argument(
        "--rollback-to",
        default=None,
        help=(
            "Stage id to roll back to and re-execute from "
            "(required with --action rollback or --action abort)"
        ),
    )
    expert.add_argument("--author", default="", help="Who issued the guidance")
    expert.set_defaults(handler=command_expert_note)

    capture = subparsers.add_parser(
        "capture-session",
        help="Snapshot an operator session's transcript (redacted) into the campaign",
    )
    capture.add_argument(
        "--config",
        required=True,
        help="Path to the campaign/iteration config.",
    )
    capture.add_argument(
        "--session",
        required=True,
        help="Operator session id to snapshot.",
    )
    capture.set_defaults(handler=command_capture_session)
    return parser


def main(argv: list[str] | None = None) -> int:

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("interrupted; persistent state was kept for resume", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
