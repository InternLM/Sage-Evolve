# Event Schema

`logs/events.jsonl` and per-iteration JSONL use one JSON object per line.

## Required fields

| Field | Meaning |
|---|---|
| `schema_version` | Event schema version |
| `event_id` | Unique stable event identity |
| `timestamp` | UTC ISO-8601 timestamp |
| `campaign_id` | Campaign-root directory name |
| `iteration` | Stable iteration identity such as `iter_003` |
| `phase` | Workflow phase |
| `event_type` | Specific event name |
| `status` | Event status |
| `message` | Concise human-readable fact |

Optional fields are `source`, `job_id`, `parent_event_id`, `artifacts`, and
`details`.

## Recommended phases

```text
planning, data, rollout, validation, training, evaluation, analysis,
infrastructure, handoff
```

Custom phases are allowed when stable within a campaign.

## Status vocabulary

```text
started, running, waiting, succeeded, failed, blocked, skipped, info
```

Use `failed` only for a terminal failed action. Use `blocked` when progress
requires a missing dependency or permission. Use `waiting` for healthy queues,
deployments, or long-running jobs.

## Details conventions

Prefer structured values:

```json
{
  "completed": 1200,
  "expected": 4520,
  "attempt": 2,
  "failure_class": "scheduling",
  "checkpoint": ".../hf-26",
  "metrics": {"naive_average": 39.2}
}
```

Record commands only after removing secrets and Authorization material. Store
large stdout/stderr, predictions, model responses, and scheduler logs as
artifacts; put their paths and hashes in the event.

## Identity rules

- Keep one `event_id` per real event; do not reuse an ID for an update.
- Connect diagnosis, repair, and retry events with `parent_event_id`.
- Keep job/build IDs in `job_id`, not only in prose.
- Use the same iteration for infrastructure retries of an unchanged recipe.
- Start a new iteration only when the scientific recipe or hypothesis changes.
