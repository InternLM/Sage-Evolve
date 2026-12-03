# Startup Guide

[English](startup-guide.md) · [简体中文](startup-guide_zh.md)

This guide covers installing `sage-evolve`, writing a `campaign.json`, and running or resuming an iteration.

All four supported Agent CLIs (`codex`, `claude_code`, `opencode`, `deepseek`) use the same config schema and 7-stage pipeline. For training environment setup, see [`training-frameworks.md`](training-frameworks.md).

## 1. Install

You need Python >= 3.11 and at least one supported Agent CLI on your `PATH` (`claude`, `codex`, `opencode`, or `dsh`; `dsh` needs Node >= 24.9.0). If you plan to run model training, also prepare a local checkout of your training framework (`xtuner`, `verl`, `slime`, `miles`, or `areal`).

```bash
git clone https://github.com/InternLM/SageEvolve.git
cd SageEvolve

pip install -e .
sage-evolve --help
```

The orchestration code under `src/` has no third-party dependencies, and `python3 -m src` works from the repo root without installing.

If you use the public data ingestion scripts (`new_data_public_ingestion`), install their helper packages:

```bash
pip install -r skills/new-data-public-ingestion/requirements-data-pipeline.txt
```

### Credentials

Never put tokens or API keys in `campaign.json` (config loading rejects credential-like keys). Use environment variables or gitignored local files instead:

- Hugging Face / public datasets: export `HF_TOKEN`, or copy `skills/new-data-public-ingestion/secrets/local_tokens.env.example` to `local_tokens.env`.
- Self-eval (`oss-eval-runner`): copy `skills/oss-eval-runner/configs/secrets.json.example` to `secrets.json` and fill in your rollout/judge endpoints and keys.
- Agent CLI: sign in or set env vars as required by your chosen CLI.

You can list required variable *names* under `required_environment` in `campaign.json` so missing keys fail fast before a run starts.

## 2. Write a campaign config

Before editing JSON, it can help to jot down the goal, base model, fixed training settings, and evaluation target in plain text (see [`examples/instruction.md`](../examples/instruction.md)).

Copy one of the framework templates into `experiments/` so the relative `"skills_root": "../skills"` path works out of the box:

```bash
mkdir -p experiments
# Default template is xtuner; see also campaign.{verl,slime,miles,areal}.example.json
cp examples/campaign.example.json experiments/campaign.json
$EDITOR experiments/campaign.json
```

Top-level fields that are always required:

| Field | Purpose |
| --- | --- |
| `schema_version` | `"1.0"` |
| `campaign_id` | Stable campaign name |
| `campaign_root` | Where iterations are written (`<campaign_root>/<iteration.id>`) |
| `skills_root` | Path to `skills/`, resolved relative to the config file |
| `iteration.id` | Directory name for this round, e.g. `iter_001` |

Pick an Agent CLI via `harness` and fill in its block:

```jsonc
// Claude Code
"harness": "claude_code",
"claude_code": {
  "binary": "claude",
  "permission_mode": "bypassPermissions", // or "acceptEdits"
  "stage_timeout_seconds": 21600
}
```

```jsonc
// Codex (default)
"harness": "codex",
"codex": {
  "binary": "codex",
  "sandbox": "workspace-write",
  "approve_for_me": true,
  "stage_timeout_seconds": 21600
}
```

```jsonc
// OpenCode
"harness": "opencode",
"opencode": {
  "binary": "opencode",
  "auto_approve": true,
  "model": "anthropic/claude-opus-4-5",
  "stage_timeout_seconds": 21600
}
```

```jsonc
// DeepSeek Harness (model is set inside the profile)
"harness": "deepseek",
"deepseek": {
  "binary": "dsh",
  "profile": "headless",
  "patches": [],
  "stage_timeout_seconds": 21600
}
```

Fill in the remaining fields for the stages you enabled (`baseline`, `iteration`, `inputs.base_model`, `inputs.training.*`, `inputs.source_dataset`, etc.). Full field reference: [`examples/README.md`](../examples/README.md).

A couple of practical notes:

- `sft-data-validator` comes with a minimal built-in JSON/JSONL structure checker (`skills/sft-data-validator/scripts/validate_sft_jsonl.py`), so you can leave `inputs.validator` unset unless you want custom rules via `inputs.validator.custom_validator` (see `custom_rules.example.py`) or your own script via `inputs.validator.script`.
- Don't edit a config while its iteration is running. When changing a scientific variable, start a new iteration ID or campaign.

## 3. Run the pipeline

### From the CLI

```bash
# Single iteration
sage-evolve run --config experiments/campaign.json

# Multiple iterations in a row
sage-evolve run --config experiments/campaign.json --auto-advance --max-iterations 5
```

If you want to step through stages gradually on a first run:

```bash
# Run through planning only (local artifacts, no training job)
./script/run_stage_gate.sh --config experiments/campaign.json --until experiment_plan --execute

# Advance through training (requires --allow-external-submit)
./script/run_stage_gate.sh --config experiments/campaign.json --until sft_runner --execute --allow-external-submit
```

### From an Agent session

Start `claude`, `codex`, `opencode`, or `dsh` in the repo root and ask:

```text
Run the Sage Evolve pipeline with config /abs/path/to/experiments/campaign.json
```

The session loads `$sage-evolve-pipeline` and calls `sage-evolve` under the hood; each stage still runs in its own isolated sub-agent process.

## 4. Status, resume, and expert interrupts

Check where an iteration stands:

```bash
sage-evolve status --config experiments/campaign.json
```

Progress is persisted in `<iteration_root>/state.json`. If a run stops or is interrupted, re-run `sage-evolve run` (with `--watch` while waiting on training/eval, or `--retry-blocked` / `--retry-failed` after fixing a blocked/failed stage). Don't delete `state.json` or hand-edit stage statuses.

To stop a live run at the next stage boundary and leave guidance for the next round:

```bash
sage-evolve expert-note \
  --config experiments/campaign.json \
  --message "Focus the next ingestion round on multi-document synthesis; skip single-hop QA."
```

## Quick reference

```bash
pip install -e .

mkdir -p experiments
cp examples/campaign.example.json experiments/campaign.json && $EDITOR experiments/campaign.json

sage-evolve run    --config experiments/campaign.json --auto-advance --max-iterations 5
sage-evolve status --config experiments/campaign.json
```
