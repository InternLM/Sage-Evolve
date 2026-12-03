---
name: sft-data-validator
description: "Run minimal built-in JSON / JSONL structural validation on candidate training datasets before training, write immutable validation_record.json and rejected/ artifacts, and support user-defined custom validation rules via --custom-validator or inputs.validator.script."
---

# Training Data Validator

Validate every candidate training JSONL file before training submission using the
bundled minimal validator `scripts/validate_sft_jsonl.py` (Python 3.11+ stdlib
only, zero external dependencies).

By design, the bundled script only enforces **minimal JSON / JSONL structural
integrity**. All dataset-specific or trainer-specific rules are left as
extensible hooks for users to define and plug in.

## 1. Plan-routing-skipped data branches

If `new_data_public_ingestion` was not selected by `experiment_plan` this
iteration, the engine marks it `skipped` and synthesizes an empty placeholder
`.jsonl` and marker JSON. Assemble the immutable `data_recipe.json` only from
branches that actually produced data; treat a routing-skipped branch as a
zero-row no-contribution stub rather than a validation failure. If the
resulting recipe has zero rows across all sources, block training.

## 2. Preserve the source

- Keep source and candidate JSONL files immutable; never point `--output-dir`
  at an input path.
- Write `validation_record.json` and `rejected/` into a fresh iteration-owned
  directory.
- Fix invalid records in a new versioned file and revalidate the full
  candidate; never silently drop rejected rows.

## 3. Built-in minimal checks

`scripts/validate_sft_jsonl.py` checks only the bare minimum out of the box:

- File exists, is non-empty, and decodes cleanly as UTF-8.
- Every line is non-empty and parses as a valid JSON object (`dict`).
- Unless `--json-only` is passed, each record contains a non-empty `messages`
  list where each entry is a JSON object with a non-empty string `role` and a
  `content` (or `tool_calls`) field.

```bash
python3 skills/sft-data-validator/scripts/validate_sft_jsonl.py \
  --input /abs/path/to/shard-00000.jsonl \
  --output-dir /abs/path/to/iter_001/results/validation_run_001
```

Pass `--json-only` if your training framework uses a non-`messages` JSONL
schema (for example `prompt`/`response` or custom keys) and you want pure
JSON-object line checks plus your own custom rules.

## 4. User-defined extensions (customize as needed)

Any stricter schema, supervision, or quality rule should be supplied by the
user rather than hardcoded in the minimal core. Common rules to add when your
model or trainer requires them:

- **Role & turn structure**: allowed role set, `system` position, role
  alternation, requiring at least one non-empty `assistant` turn or ending on
  `assistant`.
- **Reasoning / think format**: separate `reasoning_content` vs inline
  `<think>...</think>` tag pairing and non-empty answer checks.
- **Multi-turn `loss` mask policy**: boolean `loss` field validation and
  ensuring target turns are supervised while context-only turns are masked.
- **Tool-call & multimodal schemas**: `tool_calls[].function` structure,
  JSON/dict `arguments`, or `image_url` / `video_url` / `audio_url` blocks.
- **Dataset hygiene**: required metadata/provenance fields, sequence/character
  length bounds, exact/near deduplication, or contamination checks.

### How to plug in custom rules

1. **Hook module (`--custom-validator`)** — recommended: copy
   `scripts/custom_rules.example.py`, implement
   `validate_record(record: dict) -> str | None` (returning `None` for valid
   records or a short reason string for invalid ones), and pass it via
   `--custom-validator /abs/path/to/my_rules.py` (or configure
   `inputs.validator.custom_validator` in `campaign.json`):

```bash
python3 skills/sft-data-validator/scripts/validate_sft_jsonl.py \
  --input /abs/path/to/shard-00000.jsonl \
  --custom-validator /abs/path/to/my_rules.py \
  --output-dir /abs/path/to/iter_001/results/validation_run_001
```

2. **Full custom validator (`inputs.validator.script`)**: point
   `inputs.validator.script` in `campaign.json` to your own validator CLI if you
   already maintain an external validation tool (e.g. Pydantic, Pandera, or an
   internal framework validator) and want it to emit `validation_record.json`.

## 5. Pass / Block gate

The validator writes:

```text
validation_run_001/
  rejected/<stem>.rejected.jsonl   # only when invalid lines exist
  validation_record.json
```

A validation run passes (exit code `0`, `verdict == "pass"`) **only** when:

- Every expected input file exists and has `total_rows > 0`.
- `failed_files == 0`, `invalid_rows == 0`, `invalid_json_rows == 0`.
- `valid_rows == total_rows`, and total validated rows match `data_recipe.json`.

Any invalid JSON, structural failure, custom-rule rejection, or empty/missing
file emits `verdict == "blocked"` (exit code `1`) and blocks `sft_runner`.
