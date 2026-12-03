---
name: sage-evolve-pipeline
description: "Run, resume, inspect, or diagnose the repository's end-to-end training self-evolution agent pipeline. Use when Codex must connect evaluation analysis, experiment-memory update, experiment planning, data ingestion, synthesis, trajectory upgrade, validation, training, monitoring, evaluation, and logging instead of executing one skill in isolation."
---

# Sage Evolve Pipeline

Use the deterministic `sage-evolve` CLI as the orchestration authority. The
pipeline launches a scoped Codex agent for each domain stage; do not replace it
with a single unconstrained conversation that informally calls every skill.

## Start a campaign

1. Read `docs/startup-guide.md` and `examples/README.md` from the repository containing this skill.
2. Create a campaign config from `examples/campaign.example.json` outside the
   canonical `skills/` tree.
3. Fill immutable data/model hashes, the experiment parent edge, one testable
   hypothesis, enabled data branches, training budget, and explicit eval groups.
4. Keep credential values out of the config. Use environment variables or the
   target skill's documented local secret file.
5. Run `sage-evolve doctor`, `graph`, and `run --dry-run` before real work.
6. Run `sage-evolve run --config <path>`.

Do not start when placeholders remain in scientific inputs. Dry runs remain
non-mutating.

## Iteration loop

Run the 7 canonical stages in order: `evaluation_results_analyzer`,
`experiment_memory_update`, `experiment_plan`, `new_data_public_ingestion`,
`sft_data_validator`, `sft_runner`, and `self_eval_runner`. The planning stage
uses `$experiment-plan` for the plan contract and `$experiment-memory` for
experiment-ledger registration.

Keep `rollout-model-deployer` outside the pipeline; do not put it in
`pipeline.enabled_stages` or `stages`.

Carry the final `self_eval_runner` `eval_record` into the next campaign config
as `baseline.eval_record`. The next iteration starts with
`evaluation_results_analyzer`. Never add an in-state dependency from the final
evaluation back to the current analysis stage; that would create an
unschedulable cycle.

## Resume and diagnose

Use `sage-evolve status --config <path>` first. Then:

- For `waiting`, inspect the exact external job/build/endpoint identity and run
  the same command again. Use `--watch` only when periodic agent invocations are
  operationally acceptable.
- For `blocked`, correct the missing input or permission and use
  `--retry-blocked`.
- For `failed`, inspect the stage's latest `.pipeline/stages/.../attempt_NNN/`
  evidence. Retry with `--retry-failed` only after resolving the cause.
- For an interrupted `running` stage, run the pipeline again. Recovery prompts
  require reconciliation before any new external submission.

Never delete `state.json` to force progress. Never hand-edit a stage to
`succeeded`. A scientific-variable change requires a new iteration, not a
config hash override.

## Supervisor decision contract

When `pipeline` runs with the supervisor enabled (`supervisor.enabled` in the
config, or `run --supervisor`), the engine no longer halts on every non-infra
failure. Instead, whenever a stage reaches `failed` or `blocked` and the
deterministic retry policy declines, the engine invokes you once as the
**supervisor** to diagnose the root cause and decide a single action. You are
not executing the stage's own skill; you are the orchestration authority.

Read the supplied evidence JSON: the failed stage's `attempt_dir` files
(`agent_stderr.log`, `final_output.json`, `agent_stdout.json` /
`agent_events.jsonl`, `agent_transcript.jsonl`), the current `state.json`
snapshot, and `prior_supervisor_decisions` (the cross-round decision log at
`campaign_root/logs/supervisor_decisions.jsonl`). The decision log is your
persistent memory across attempts, rounds, and iterations — do not repeat a
decision that already failed for the same root cause; escalate to `stop`.

Classify the root cause, then choose exactly one action and return the decision
JSON (`action`, `reason`, `root_cause_class`, optional `resubmit_external_job`,
`notes`):

- `retry` — environment / adapter / infrastructure / scheduling faults, or an
  agent-judgment mistake a fresh attempt on the same frozen inputs can fix
  (e.g. wrong artifact-path notation, a transient tool error). Re-running must
  be safe.
- `skip` — the stage is non-essential to this iteration's hypothesis and the
  pipeline can still yield a valid result without it. Only when the stage contract
  permits skip; the engine refuses an illegal skip and stops instead.
- `stop` — scientific or data-integrity failures, anything needing new inputs
  or a config change, or genuine ambiguity. When in doubt, stop.

Idempotency for expensive stages (`sft_runner`, `self_eval_runner`): a `retry`
must never double-submit an external job. If a submission already exists on
disk, `retry` means re-enter to monitor/harvest it — for `sft_runner` the
engine-owned train monitor takes over automatically. Only set
`resubmit_external_job=true` when the evidence proves no usable job exists and a
fresh submission is truly required; the engine refuses it unless
`supervisor.allow_external_resubmit` is set, so prefer `stop` when resubmission
is forbidden. `reason` must cite the specific evidence behind the root cause.
Never print credentials.

## Expert interrupt

A running pipeline is headless and cannot read the operator's conversation. When
a human expert needs to redirect a run mid-flight, record the guidance with
`sage-evolve expert-note --config <path> --message "<verbatim guidance>"`, adding
`--skill <name>` (repeatable) to attribute it to a target skill and `--context
"<quote>"` for conversational context. Three actions, in increasing force:

- `--action note` — **record only**, pipeline keeps running. Use for pure
  knowledge the run should remember (logged + mirrored to skill evidence) that
  needs no stage redone.
- `--action stop` (default) — record and **halt at the next stage boundary**,
  leaving pending work pending; resume cleanly on the next `run`.
- `--action rollback --rollback-to <stage_id>` — record, then **reset that stage
  and all of its downstream dependents to `pending`**, inject the correction as
  *pending guidance* into the re-run stage's agent context, and halt. The next
  `run` re-executes from `<stage_id>` with the correction inline. `<stage_id>`
  must be an enabled canonical stage; config-disabled stages are never
  resurrected. Rollback does **not** edit the iteration config or re-freeze the
  config/skills manifest — a change that needs a new scientific variable still
  requires a new iteration.

The command writes an inbox file under `iteration_root/.pipeline/expert_inbox/`
and signals the live engine (SIGUSR1, PID read from `run.lock`, only if the
process declared an expert-interrupt capability marker — never blind-signalled).
The engine drains the inbox only at a **stage boundary** — never mid-stage — so a
stop or rollback takes effect after the current stage commits, never by aborting
an in-flight external job. On rollback, external-job submission artifacts
(`train_submission.json`, `eval_submission*.json`) for any reset
`sft_runner`/`self_eval_runner` are deleted so re-run genuinely resubmits instead
of re-attaching the old job. Pending guidance is consumed once and cleared after
the stage succeeds. Each interrupt is appended to the campaign-scoped
`logs/expert_guidance.jsonl` with the runtime snapshot (iteration, stage boundary,
per-stage status, latest eval) plus `action_taken`, `rollback_to`, and
`reset_stages`. If no live process holds the lock,
the guidance is logged immediately (and, for rollback, the state reset is applied
to `state.json` on disk) so nothing is lost. A `halted_by_expert` run resumes
cleanly on the next `run`. Never put credentials in `--message`. Always pass
`--config <path>` explicitly so steering works identically across all harnesses
(`claude_code`, `codex`, `opencode`, `deepseek`).

## Completion

Report the campaign root, iteration, final state path, experiment tree, final
checkpoint, evaluation record, and analysis report.
Keep `waiting`, infrastructure failure, scientific failure, and inconclusive
evaluation distinct.
