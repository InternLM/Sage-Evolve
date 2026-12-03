# Campaign 配置说明

[English](README.md) · [简体中文](README_zh.md)

`campaign.json` 是 Sage Evolve 单轮迭代的输入配置，决定启用哪些 Stage、使用哪个 Agent Harness、训练框架、数据与评测口径。

建议把模板复制到 `experiments/campaign.json`，模板里的相对路径 `"skills_root": "../skills"` 可以直接生效：

- `xtuner`（默认）：[`campaign.example.json`](campaign.example.json)
- `verl`：[`campaign.verl.example.json`](campaign.verl.example.json)
- `slime`：[`campaign.slime.example.json`](campaign.slime.example.json)
- `miles`：[`campaign.miles.example.json`](campaign.miles.example.json)
- `areal`：[`campaign.areal.example.json`](campaign.areal.example.json)
- 自然语言任务底稿模板：[`instruction.md`](instruction.md)

Stage 顺序与依赖定义见 [`src/core/stages.py`](../src/core/stages.py)（可用 `sage-evolve graph --config <path>` 查看）。

## 顶层字段

| 字段 | 类型 | 必填与说明 |
| --- | --- | --- |
| `schema_version` | string | 必填，固定 `"1.0"`。 |
| `campaign_id` | string | 必填，稳定的 campaign 标识。 |
| `campaign_root` | path | 必填，campaign 根目录（相对配置文件解析）；各轮落在 `<campaign_root>/<iteration.id>`。 |
| `skills_root` | path | 必填，指向仓库的 `skills/` 目录（相对配置文件解析）。 |
| `required_environment` | string[] | 可选，只写环境变量**名称**（不要写值），启动前由 `doctor` 检查是否存在。 |
| `baseline` | object | `relation="child"` 时通常必填（父 checkpoint 与评测记录）。 |
| `iteration` | object | 必填，`iteration.id` 标识本轮目录名。 |
| `inputs` | object | 必填，按启用的 Stage 填写对应字段。 |
| `harness` | enum | 可选，默认 `codex`；可选 `codex` / `claude_code` / `opencode` / `deepseek`。 |
| `codex` / `claude_code` / `opencode` / `deepseek` | object | 各后端配置块；加载时全部做结构校验，运行时只有 `harness` 选中的那个生效。 |
| `pipeline` | object | 可选，配置 `enabled_stages`。 |
| `stages` | object | 可选，按 Stage 注入额外 `instructions` 或 `retry` 策略。 |

## `baseline` 与 `iteration`

### `baseline`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `baseline.experiment_id` | string | 基线或父实验 ID。 |
| `baseline.checkpoint` | path | 父 checkpoint 目录；`relation="child"` 时 planning preflight 要求可访问。 |
| `baseline.eval_record` | file path | 上一轮 `self_eval_runner` 产出的评测记录，作为本轮分析入口。 |
| `baseline.result` | string / object | 可选，基线摘要。 |

### `iteration`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `iteration.id` | string | 必填，如 `iter_001`。 |
| `iteration.experiment_id` | string | 本轮实验节点 ID。 |
| `iteration.relation` | string | `root` 或 `child`。 |
| `iteration.parent_experiment_id` | string | `relation="child"` 时必填，指向直接父实验。 |
| `iteration.hypothesis` | string | 本轮可证伪假设。 |
| `iteration.change_summary` | string | 相对父实验的改动摘要。 |
| `iteration.changed_variables` | string[] | 本轮改变的科学变量列表。 |

## `inputs`

### 通用字段

| 字段 | 类型 | 说明 | 相关 Stage |
| --- | --- | --- | --- |
| `inputs.objective` | string | 本轮实验目标。 | `experiment_plan` |
| `inputs.base_model` | dir path | 本轮训练加载的基座模型。 | `sft_runner` |
| `inputs.parent_checkpoint` | dir path | 直接父 checkpoint（首轮通常与 `base_model` 相同）。 | `sft_runner` |
| `inputs.source_dataset` | file path | 待校验的不可变源 JSONL。 | `sft_data_validator` |
| `inputs.public_data_target` | string | 公开数据目标描述（benchmark、子能力、语言、license 约束等）。 | `new_data_public_ingestion` |
| `inputs.eval_groups` | string[] | 本轮启用的评测组名称列表。 | `self_eval_runner` |

### `inputs.validator`（可选）

`sft-data-validator` 自带零依赖基础校验脚本 `skills/sft-data-validator/scripts/validate_sft_jsonl.py`，不配置也能跑，默认检查 JSON / JSONL 与 `messages` 结构。需要扩展或替换时再填：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `inputs.validator.custom_validator` | file path | 可选，自定义 Python 规则模块（实现 `validate_record(record) -> str \| None`，参考 `custom_rules.example.py`）。 |
| `inputs.validator.script` | file path | 可选，完全替换为自定义校验脚本。 |
| `inputs.validator.python` | file path | 可选，覆盖默认 `python3` 解释器。 |

### `inputs.training_budget` 与 `inputs.training`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `inputs.training_budget.epochs` | number | 训练 epoch 数。 |
| `inputs.training_budget.preferred_gpus` / `minimum_gpus` | int | 期望与最低 GPU 数（`preferred_gpus >= minimum_gpus`）。 |
| `inputs.training.framework` | enum | 默认 `xtuner`；可选 `xtuner`、`verl`、`slime`、`miles`、`areal`。环境配置见 [`docs/training-frameworks_zh.md`](../docs/training-frameworks_zh.md)。 |
| `inputs.training.framework_root` | dir path | 所选框架的本地 checkout 目录（`xtuner` 兼容旧字段 `xtuner_path`）。 |
| `inputs.training.config_template` / `meta_template` | file path | 仅 `xtuner` 可选：训练配置模板与数据 meta 模板。 |
| `inputs.training.megatron_root` | dir path | 仅 `slime` / `miles` 必填：本机 Megatron-LM checkout 目录。 |
| `inputs.training.model_args_file` | file path | 仅 `slime` / `miles` 必填：`slime` 为 `.sh`，`miles` 为 `.py`。 |
| `inputs.training.torch_dist_root` | dir path | 仅 `slime` / `miles` 必填：可写的 HF → Megatron 转换缓存目录。 |
| `inputs.training.gpus_per_node` / `num_nodes` | int | 可选，每节点 GPU 数与节点数（单机默认 `1`）。 |
| `inputs.training.venv_activate` / `conda_env` / `conda_sh` | string | 可选，训练前自动激活指定虚拟环境或 conda 环境。 |
| `inputs.training.max_steps` / `sequence_length` / `global_batch_size` / `seed` | int | 冻结的训练控制超参。 |

### `inputs.self_eval`（可选）

启用 `self_eval_runner` 时，由 `oss-eval-runner` 根据 `inputs.eval_groups` 与数据集配置执行评测；可通过可选 `inputs.self_eval` 覆盖并发、超时等运行参数。评测所需的 rollout / judge API key 放在被 git 忽略的 `skills/oss-eval-runner/configs/secrets.json` 中（参考同目录 `secrets.json.example`）。

## Agent Harness 配置

`harness` 选择执行各 Stage 的 Agent CLI，允许 `codex`（默认）、`claude_code`、`opencode`、`deepseek`。四个后端共用同一套 prompt 与结构化输出契约，适配实现位于 [`src/harness/`](../src/harness/)。

### `codex`

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `binary` | `codex` | Codex CLI 路径。 |
| `sandbox` | `workspace-write` | `read-only` / `workspace-write` / `danger-full-access`。 |
| `approve_for_me` | `true` | 无人值守自动批准。 |
| `stage_timeout_seconds` | `21600` | 单 Stage 超时秒数。 |
| `capacity_retry_attempts` / `capacity_retry_backoff_seconds` | `3` / `5` | 瞬时过载重试次数与间隔。 |
| `model` / `profile` / `extra_args` | `null` / `null` / `[]` | 可选覆盖项（`extra_args` 不得含凭据）。 |

### `claude_code`

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `binary` | `claude` | Claude Code CLI 路径。 |
| `permission_mode` | `acceptEdits` | `default` / `plan` / `acceptEdits` / `bypassPermissions`。 |
| `add_dirs` | `[]` | 额外授权可写目录（campaign 根自动授予）。 |
| `settings` | `null` | 可选 `--settings` 路径或 JSON。 |
| `stage_timeout_seconds` | `21600` | 单 Stage 超时秒数。 |
| `capacity_retry_attempts` / `capacity_retry_backoff_seconds` | `3` / `5` | 瞬时过载重试次数与间隔。 |
| `model` / `small_fast_model` / `base_url` / `auth_token_env` | `null` | 可选模型覆盖与自部署 Anthropic 兼容端点（设置 `base_url` 时必须同时设置 `model`）。 |
| `env` / `stage_overrides` / `extra_args` | `{}` / `{}` / `[]` | 可选子进程环境变量与按 Stage 的模型/端点覆盖。 |

### `opencode`

`opencode run` 不支持 schema flag，输出契约随 prompt 下发，由编排层检查 `final_output.json`。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `binary` | `opencode` | OpenCode CLI 路径。 |
| `auto_approve` | `true` | 传 `--auto`，无人值守必需。 |
| `model` | `null` | 格式为 `provider/model`，如 `anthropic/claude-opus-4-5`。 |
| `agent` / `variant` / `extra_args` | `null` / `null` / `[]` | 可选透传参数。 |
| `stage_timeout_seconds` | `21600` | 单 Stage 超时秒数。 |

### `deepseek`

DeepSeek Harness（`dsh`，需 Node >= 24.9.0）同样通过 `final_output.json` 校验输出；模型由 profile 决定，不提供 `deepseek.model` 字段。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `binary` | `dsh` | DeepSeek CLI 路径。 |
| `profile` | `headless` | 传 `--profile`。 |
| `patches` | `[]` | 传 `--patch` 的配置文件路径列表。 |
| `stage_timeout_seconds` | `21600` | 单 Stage 超时秒数。 |
| `extra_args` | `[]` | 追加参数（不得含凭据）。 |

## `pipeline` 与 `stages`

| 字段 | 说明 |
| --- | --- |
| `pipeline.enabled_stages` | 启用的 Stage ID 列表，按 canonical 顺序执行；省略时启用全部 7 个 Stage。 |
| `stages.<stage_id>.instructions` | 追加到对应 Stage prompt 的任务级说明。 |
| `stages.<stage_id>.retry` | 可选失败自动重试：`max_attempts`、`backoff_seconds`、`retry_on`（`failed` / `blocked`）。 |

## 凭据边界

以下内容禁止写入 `campaign.json`（只走环境变量或 git 忽略的本地 secret 文件）：

- 公开数据下载 token（如 `HF_TOKEN`，或 `skills/new-data-public-ingestion/secrets/local_tokens.env`）
- 自评测 API key（`skills/oss-eval-runner/configs/secrets.json`）
- 任何密码、Bearer token 或私钥内容
