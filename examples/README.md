# Campaign Configuration Reference

[English](README.md) · [简体中文](README_zh.md)

`campaign.json` defines the input contract for one Sage Evolve iteration: which stages run, which Agent CLI executes them, and the training, data, and evaluation settings.

Copy a template into `experiments/campaign.json` so the relative `"skills_root": "../skills"` path resolves cleanly:

- `xtuner` (default): [`campaign.example.json`](campaign.example.json)
- `verl`: [`campaign.verl.example.json`](campaign.verl.example.json)
- `slime`: [`campaign.slime.example.json`](campaign.slime.example.json)
- `miles`: [`campaign.miles.example.json`](campaign.miles.example.json)
- `areal`: [`campaign.areal.example.json`](campaign.areal.example.json)
- Plain-text instruction draft: [`instruction.md`](instruction.md)

Canonical stage order and dependencies are defined in [`src/core/stages.py`](../src/core/stages.py) (inspect with `sage-evolve graph --config <path>`).

## Top-level fields

| Field | Type | Notes |
| --- | --- | --- |
| `schema_version` | string | Required, `"1.0"`. |
| `campaign_id` | string | Required, stable campaign name. |
| `campaign_root` | path | Required, campaign output root (resolved relative to the config file); iterations live under `<campaign_root>/<iteration.id>`. |
| `skills_root` | path | Required, path to `skills/` (resolved relative to the config file). |
| `required_environment` | string[] | Optional, env-var *names* only (never values), checked by `doctor`. |
| `baseline` | object | Usually required when `iteration.relation == "child"` (parent checkpoint and eval record). |
| `iteration` | object | Required; `iteration.id` sets this round's directory name. |
| `inputs` | object | Required; fill fields needed by the stages you enabled. |
| `harness` | enum | Optional, defaults to `codex`; one of `codex`, `claude_code`, `opencode`, `deepseek`. |
| `codex` / `claude_code` / `opencode` / `deepseek` | object | Per-harness config blocks; all present blocks are validated on load, only the selected `harness` runs. |
| `pipeline` | object | Optional, configures `enabled_stages`. |
| `stages` | object | Optional, per-stage `instructions` or `retry` overrides. |

## `baseline` and `iteration`

### `baseline`

| Field | Type | Notes |
| --- | --- | --- |
| `baseline.experiment_id` | string | Baseline or parent experiment ID. |
| `baseline.checkpoint` | path | Parent checkpoint directory; required for child planning preflight. |
| `baseline.eval_record` | file path | Previous `self_eval_runner` eval record, consumed by `evaluation_results_analyzer`. |
| `baseline.result` | string / object | Optional baseline summary. |

### `iteration`

| Field | Type | Notes |
| --- | --- | --- |
| `iteration.id` | string | Required, e.g. `iter_001`. |
| `iteration.experiment_id` | string | Experiment node ID for this round. |
| `iteration.relation` | string | `root` or `child`. |
| `iteration.parent_experiment_id` | string | Required when `relation == "child"`; points to the direct parent. |
| `iteration.hypothesis` | string | Falsifiable hypothesis for this round. |
| `iteration.change_summary` | string | Summary of what changed relative to the parent. |
| `iteration.changed_variables` | string[] | List of scientific variables modified this round. |

## `inputs`

### Common fields

| Field | Type | Notes | Used by |
| --- | --- | --- | --- |
| `inputs.objective` | string | Goal for this iteration. | `experiment_plan` |
| `inputs.base_model` | dir path | Base model loaded for training. | `sft_runner` |
| `inputs.parent_checkpoint` | dir path | Direct parent checkpoint (usually `base_model` on round 1). | `sft_runner` |
| `inputs.source_dataset` | file path | Immutable source JSONL to validate. | `sft_data_validator` |
| `inputs.public_data_target` | string | Target benchmark, capability, language, and license constraints. | `new_data_public_ingestion` |
| `inputs.eval_groups` | string[] | Evaluation groups to run this iteration. | `self_eval_runner` |

### `inputs.validator` (optional)

`sft-data-validator` includes a zero-dependency minimal JSON/JSONL and `messages` structure checker (`skills/sft-data-validator/scripts/validate_sft_jsonl.py`) that works with no configuration. Set `inputs.validator` only to extend or replace it:

| Field | Type | Notes |
| --- | --- | --- |
| `inputs.validator.custom_validator` | file path | Optional Python module defining `validate_record(record) -> str \| None` (see `custom_rules.example.py`). |
| `inputs.validator.script` | file path | Optional custom validator script replacing the bundled one. |
| `inputs.validator.python` | file path | Optional Python interpreter override. |

### `inputs.training_budget` and `inputs.training`

| Field | Type | Notes |
| --- | --- | --- |
| `inputs.training_budget.epochs` | number | Number of training epochs. |
| `inputs.training_budget.preferred_gpus` / `minimum_gpus` | int | Desired and minimum GPU counts (`preferred_gpus >= minimum_gpus`). |
| `inputs.training.framework` | enum | Defaults to `xtuner`; one of `xtuner`, `verl`, `slime`, `miles`, `areal`. Environment setup: [`docs/training-frameworks.md`](../docs/training-frameworks.md). |
| `inputs.training.framework_root` | dir path | Local checkout of the selected framework (`xtuner` also accepts legacy `xtuner_path`). |
| `inputs.training.config_template` / `meta_template` | file path | Optional (`xtuner` only): training config and dataset meta templates. |
| `inputs.training.megatron_root` | dir path | Required (`slime` / `miles` only): local Megatron-LM checkout. |
| `inputs.training.model_args_file` | file path | Required (`slime` / `miles` only): `.sh` for `slime`, `.py` for `miles`. |
| `inputs.training.torch_dist_root` | dir path | Required (`slime` / `miles` only): writable HF-to-Megatron conversion cache directory. |
| `inputs.training.gpus_per_node` / `num_nodes` | int | Optional GPUs per node and node count (default `1` node). |
| `inputs.training.venv_activate` / `conda_env` / `conda_sh` | string | Optional venv or conda environment activated automatically before training. |
| `inputs.training.max_steps` / `sequence_length` / `global_batch_size` / `seed` | int | Frozen training controls. |

### `inputs.self_eval` (optional)

When `self_eval_runner` is enabled, `oss-eval-runner` runs the allowlisted evaluation suites under `inputs.eval_groups`. Use optional `inputs.self_eval` to override concurrency or timeouts. Store rollout/judge API keys in gitignored `skills/oss-eval-runner/configs/secrets.json` (see `secrets.json.example`).

## Agent Harness configuration

`harness` picks the Agent CLI used to execute stages: `codex` (default), `claude_code`, `opencode`, or `deepseek`. All four share the same prompt builder and structured output contract; adapters live in [`src/harness/`](../src/harness/).

### `codex`

| Field | Default | Notes |
| --- | --- | --- |
| `binary` | `codex` | Path to Codex CLI. |
| `sandbox` | `workspace-write` | `read-only`, `workspace-write`, or `danger-full-access`. |
| `approve_for_me` | `true` | Auto-approve unattended tool calls. |
| `stage_timeout_seconds` | `21600` | Per-stage timeout in seconds. |
| `capacity_retry_attempts` / `capacity_retry_backoff_seconds` | `3` / `5` | Retries and backoff on transient overload errors. |
| `model` / `profile` / `extra_args` | `null` / `null` / `[]` | Optional overrides (`extra_args` must not carry secrets). |

### `claude_code`

| Field | Default | Notes |
| --- | --- | --- |
| `binary` | `claude` | Path to Claude Code CLI. |
| `permission_mode` | `acceptEdits` | `default`, `plan`, `acceptEdits`, or `bypassPermissions`. |
| `add_dirs` | `[]` | Extra writable directories (campaign root is added automatically). |
| `settings` | `null` | Optional `--settings` path or JSON string. |
| `stage_timeout_seconds` | `21600` | Per-stage timeout in seconds. |
| `capacity_retry_attempts` / `capacity_retry_backoff_seconds` | `3` / `5` | Retries and backoff on transient overload errors. |
| `model` / `small_fast_model` / `base_url` / `auth_token_env` | `null` | Optional model overrides or self-hosted Anthropic-compatible endpoint (`base_url` requires `model`). |
| `env` / `stage_overrides` / `extra_args` | `{}` / `{}` / `[]` | Optional subprocess env vars and per-stage model/endpoint overrides. |

### `opencode`

`opencode run` has no schema flag, so the output contract is passed in the prompt and validated via `final_output.json`.

| Field | Default | Notes |
| --- | --- | --- |
| `binary` | `opencode` | Path to OpenCode CLI. |
| `auto_approve` | `true` | Passes `--auto` (required for unattended runs). |
| `model` | `null` | `provider/model` format, e.g. `anthropic/claude-opus-4-5`. |
| `agent` / `variant` / `extra_args` | `null` / `null` / `[]` | Optional CLI flags. |
| `stage_timeout_seconds` | `21600` | Per-stage timeout in seconds. |

### `deepseek`

DeepSeek Harness (`dsh`, requires Node >= 24.9.0) also validates output via `final_output.json`. Models are configured inside the profile, so `deepseek.model` is not supported.

| Field | Default | Notes |
| --- | --- | --- |
| `binary` | `dsh` | Path to `dsh`. |
| `profile` | `headless` | Passed to `--profile`. |
| `patches` | `[]` | Config patch paths passed to `--patch`. |
| `stage_timeout_seconds` | `21600` | Per-stage timeout in seconds. |
| `extra_args` | `[]` | Extra flags (must not carry secrets). |

## `pipeline` and `stages`

| Field | Notes |
| --- | --- |
| `pipeline.enabled_stages` | Ordered list of stage IDs to run; omit to enable all 7 stages. |
| `stages.<stage_id>.instructions` | Extra task instructions appended to that stage's prompt. |
| `stages.<stage_id>.retry` | Optional automatic retries: `max_attempts`, `backoff_seconds`, `retry_on` (`failed` / `blocked`). |

## Credentials

Never write secrets into `campaign.json`; keep them in environment variables or gitignored local files:

- Dataset download tokens (e.g. `HF_TOKEN`, or `skills/new-data-public-ingestion/secrets/local_tokens.env`)
- Self-eval API keys (`skills/oss-eval-runner/configs/secrets.json`)
- Any password, bearer token, or private key
