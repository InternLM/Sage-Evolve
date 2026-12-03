---
name: iteration-logger
description: Record an append-only, auditable timeline for autonomous experiment campaigns and every iteration. Use when an agent must expose what it is doing across data preparation, rollout, validation, training, evaluation, analysis, long scheduler waits, failures, retries, and handoffs; preserve job and artifact identities; or render a human-readable progress report without relying on the chat transcript.
---

# Iteration Logger

Record operational facts so another person or resumed agent can determine what
happened, what is running, where outputs live, and what should happen next.
Logging observes a workflow; it does not choose data, submit jobs, or decide
scientific conclusions.

## Contract

- Treat `logs/events.jsonl` as the append-only source of truth.
- Use one stable `iter_NNN` identity for each scientific iteration.
- Record an event before and after every long-running or externally mutating
  action.
- Record scheduler and infrastructure retries under the same scientific
  iteration; a retry is not a new experiment.
- Store raw command output in iteration-owned files and log only paths, hashes,
  concise status, and identifiers.
- Never log credentials, Authorization headers, protected evaluation items,
  hidden prompts, or unrelated environment variables.

Read [references/event-schema.md](references/event-schema.md) before adding a
custom event type or details payload.

## Initialize a campaign log

Use a campaign root that already owns the experiment artifacts:

```bash
LOGGER=.agents/skills/iteration-logger/scripts/log_event.py
CAMPAIGN_ROOT=/absolute/path/to/experiments/campaign_name

python "${LOGGER}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --iteration iter_001 \
  --phase planning \
  --event-type iteration_started \
  --status started \
  --message "Started iteration 001 with a frozen data hypothesis"
```

The script creates:

```text
<campaign_root>/logs/
  events.jsonl
  iterations/
    iter_001.jsonl
```

Provide `--event-id` when a caller needs retry-safe identity. Duplicate event
IDs are rejected rather than silently overwritten.

## Events to record

Record at least these boundaries when they occur:

1. Iteration start, objective, parent checkpoint, and hypothesis reference.
2. Data source, target manifest, recipe, and validation artifact creation.
3. Rollout or synthesis start, periodic progress, completion, and failure.
4. SFT submission, scheduler identity, queue/running status, step progress,
   terminal state, and checkpoint validation.
5. Evaluation submission, build identity, prediction/scorer progress,
   terminal state, and result paths.
6. Result analysis, decision artifact, next action, and iteration completion.
7. Any infrastructure failure, diagnosis, repair, and retry lineage.

Use concise messages. Put structured counts, metrics, commands, and paths in
`--details-json`, `--artifact`, and `--job-id`:

```bash
python "${LOGGER}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --iteration iter_001 \
  --phase training \
  --event-type train_submitted \
  --status running \
  --job-id sft-example-12345 \
  --artifact experiments/campaign_name/iter_001/scripts/submit_sft.sh \
  --details-json '{"gpu_count":16,"attempt":1}' \
  --message "Submitted SFT and entered scheduler monitoring"
```

## Long waits and progress

Do not disappear during deployment, queueing, training, rollout, or scoring.
Write a heartbeat when status changes or after a meaningful interval. Include:

- Completed and expected work.
- Queue/running state and last activity time.
- Current job/build/model identity.
- Whether progress is healthy, stale, failed, or awaiting capacity.
- The next condition that will end the wait.

Avoid high-frequency noise. A heartbeat should add new timing or progress
evidence, not repeat an unchanged sentence every few seconds.

## Failures and retries

Use distinct events for failure, diagnosis, repair, and retry. Preserve the
original job, attempt, config, and log paths. Link retry events with
`--parent-event-id` and details such as `retry_of_job_id`.

Classify failures in details as one of:

```text
hypothesis, attribution, data_evidence, training_infrastructure,
evaluation_infrastructure, scheduling, unknown
```

Do not record an infrastructure retry as a new recipe or model result.

## Render the timeline

Generate a human-readable report at any time:

```bash
python .agents/skills/iteration-logger/scripts/render_timeline.py \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --iteration iter_001
```

The report shows the latest state, event counts, jobs, artifacts, failures,
and ordered timeline. Regenerate it from JSONL; never hand-edit the rendered
Markdown as the authoritative log.

## Handoff

Before yielding, interruption, or completion, append a `handoff` event with:

- Current phase and status.
- Last completed operation.
- Running jobs or builds.
- Exact artifact and log paths.
- Known blocker or next condition.
- Concrete next action.

Return the campaign log path and latest rendered timeline. Do not claim an
iteration is complete until all required terminal events and result artifacts
exist.
