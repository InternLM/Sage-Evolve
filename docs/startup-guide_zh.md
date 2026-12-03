# 上手指南

[English](startup-guide.md) · [简体中文](startup-guide_zh.md)

这篇文档说明怎么安装 `sage-evolve`、写好一份 `campaign.json`，然后启动和恢复迭代。

`codex`、`claude_code`、`opencode`、`deepseek` 四个后端共用同一套配置和 7-Stage 流程。各训练框架的本地环境要求见 [`training-frameworks_zh.md`](training-frameworks_zh.md)。

## 1. 安装

环境要求：Python >= 3.11，`PATH` 里装有至少一个支持的 Agent CLI（`claude`、`codex`、`opencode` 或 `dsh`，其中 `dsh` 需要 Node >= 24.9.0）。如果要跑模型训练，还需要准备对应训练框架（`xtuner`、`verl`、`slime`、`miles` 或 `areal`）的本地代码与环境。

```bash
git clone https://github.com/InternLM/SageEvolve.git
cd SageEvolve

pip install -e .
sage-evolve --help
```

`src/` 下的编排代码只用标准库，不想安装的话也可以直接在仓库根目录跑 `python3 -m src`。

如果用到公开数据下载脚本（`new_data_public_ingestion`），按需装一下它的依赖：

```bash
pip install -r skills/new-data-public-ingestion/requirements-data-pipeline.txt
```

### 凭据配置

不要把 token 或 API key 写进 `campaign.json`（加载配置时会直接拦截）。统一放环境变量或本地被 git 忽略的 secret 文件：

- Hugging Face / 公开数据集：导出 `HF_TOKEN`，或复制 `skills/new-data-public-ingestion/secrets/local_tokens.env.example` 为同目录的 `local_tokens.env`。
- 自评测（`oss-eval-runner`）：复制 `skills/oss-eval-runner/configs/secrets.json.example` 为 `secrets.json`，填好 rollout 和 judge 的地址与密钥。
- Agent CLI：按所选 CLI 自己的方式登录或配置环境变量。

在 `campaign.json` 的 `required_environment` 里只填变量名，启动前会自动检查是否存在。

## 2. 准备配置文件

动 JSON 之前，可以先用自然语言列一下实验目标、基座模型、冻结超参和评测口径（参考 [`examples/instruction.md`](../examples/instruction.md)）。

把模板复制到 `experiments/` 目录，这样模板里的相对路径 `"skills_root": "../skills"` 直接生效：

```bash
mkdir -p experiments
# 默认是 xtuner 模板；另外还有 campaign.{verl,slime,miles,areal}.example.json
cp examples/campaign.example.json experiments/campaign.json
$EDITOR experiments/campaign.json
```

几个始终必填的顶层字段：

| 字段 | 说明 |
| --- | --- |
| `schema_version` | 固定 `"1.0"` |
| `campaign_id` | campaign 名称 |
| `campaign_root` | 实验输出根目录，每轮落在 `<campaign_root>/<iteration.id>` |
| `skills_root` | `skills/` 路径，按配置文件所在目录解析 |
| `iteration.id` | 本轮目录名，例如 `iter_001` |

通过 `harness` 选定 Agent CLI 并填写对应配置块：

```jsonc
// Claude Code
"harness": "claude_code",
"claude_code": {
  "binary": "claude",
  "permission_mode": "bypassPermissions", // 或 "acceptEdits"
  "stage_timeout_seconds": 21600
}
```

```jsonc
// Codex（默认）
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
// DeepSeek Harness（模型由 profile 指定）
"harness": "deepseek",
"deepseek": {
  "binary": "dsh",
  "profile": "headless",
  "patches": [],
  "stage_timeout_seconds": 21600
}
```

其余字段只填你启用的 Stage 用到的部分（`baseline`、`iteration`、`inputs.base_model`、`inputs.training.*`、`inputs.source_dataset` 等）。完整字段表见 [`examples/README_zh.md`](../examples/README_zh.md)。

两点说明：

- `sft-data-validator` 自带基础 JSON/JSONL 结构校验（`skills/sft-data-validator/scripts/validate_sft_jsonl.py`），默认不配 `inputs.validator` 也能跑。需要补充业务规则时，用 `inputs.validator.custom_validator` 挂自己的脚本（参考 `custom_rules.example.py`），或者用 `inputs.validator.script` 整套替换。
- 不要在某轮运行中途去改它的配置。要换实验变量，新起一个 iteration ID 或新 campaign。

## 3. 启动运行

### 直接用 CLI

```bash
# 跑单轮
sage-evolve run --config experiments/campaign.json

# 连续跑多轮
sage-evolve run --config experiments/campaign.json --auto-advance --max-iterations 5
```

第一次跑想按阶段逐步放行，可以用 `run_stage_gate.sh`：

```bash
# 只跑到规划阶段（纯本地产物，不提交训练）
./script/run_stage_gate.sh --config experiments/campaign.json --until experiment_plan --execute

# 放到训练阶段（需要加 --allow-external-submit）
./script/run_stage_gate.sh --config experiments/campaign.json --until sft_runner --execute --allow-external-submit
```

### 在 Agent 会话里启动

在仓库根目录打开 `claude`、`codex`、`opencode` 或 `dsh`，直接发一句：

```text
运行 Sage Evolve pipeline，配置文件在 /绝对路径/experiments/campaign.json
```

会话会加载 `$sage-evolve-pipeline`，底层仍然走 `sage-evolve` CLI，每个阶段各自起独立子进程执行。

## 4. 状态查看、续跑与专家介入

查看当前进度：

```bash
sage-evolve status --config experiments/campaign.json
```

运行状态记在 `<iteration_root>/state.json`。进程中断或停住时直接重跑 `sage-evolve run`（等待训练/评测可加 `--watch`，修复阻塞或失败后加 `--retry-blocked` / `--retry-failed`），不要删 `state.json`，也不要手动改阶段状态。

想在运行中途叫停并留下下一轮指导：

```bash
sage-evolve expert-note \
  --config experiments/campaign.json \
  --message "下一轮数据接入聚焦多文档综合推理，跳过单跳问答数据。"
```

## 常用命令速查

```bash
pip install -e .

mkdir -p experiments
cp examples/campaign.example.json experiments/campaign.json && $EDITOR experiments/campaign.json

sage-evolve run    --config experiments/campaign.json --auto-advance --max-iterations 5
sage-evolve status --config experiments/campaign.json
```
