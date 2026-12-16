<div align="center">

<h1 align="center">Sage Evolve</h1>

<p align="center"><strong>让动态观测驱动模型自进化</strong></p>

<p align="center">由黑盒动态观测驱动的后训练自动化框架：Agent 循环执行 <code>能力诊断 → 实验规划 → 数据构建 → 模型训练 → 效果验证</code>，在迭代中同步改进模型、评测集与研究技能。</p>

<p align="center">
  <a href="https://sage-evolve.github.io/"><img src="https://img.shields.io/badge/Project-Website-00866F?style=flat&amp;labelColor=4B5563" alt="Project Website"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.24800"><img src="https://img.shields.io/badge/arXiv-2612.24800-B31B1B?style=flat&amp;labelColor=4B5563" alt="arXiv Paper"></a>&nbsp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-6B7280?style=flat&amp;logo=python&amp;logoColor=FFD43B&amp;labelColor=4B5563" alt="Python 3.11+"></a>&nbsp;
  <a href="docs/training-frameworks_zh.md"><img src="https://img.shields.io/badge/Training%20Backends-5%20(XTuner%20%7C%20verl%20%7C%20slime%20%7C%20miles%20%7C%20AReaL)-00866F?style=flat&amp;labelColor=4B5563" alt="5 Training Backends"></a>&nbsp;
  <a href="src/harness/"><img src="https://img.shields.io/badge/Harnesses-4%20(Claude%20%7C%20Codex%20%7C%20OpenCode%20%7C%20DeepSeek)-00866F?style=flat&amp;labelColor=4B5563" alt="4 Agent Harnesses"></a>&nbsp;
  <a href="skills/"><img src="https://img.shields.io/badge/Domain%20Skills-10-00866F?style=flat&amp;labelColor=4B5563" alt="10 Domain Skills"></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0 License"></a>
</p>

<p align="center">
  <a href="https://sage-evolve.github.io/">项目主页</a> ·
  <a href="https://arxiv.org/abs/2612.24800">技术报告</a> ·
  <a href="#项目概览">项目概览</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="#任务案例">任务案例</a> ·
  <a href="#支持的后端">支持后端</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#文档">文档</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <img src="docs/assets/sageevolve-banner.gif" alt="Sage Evolve 封面横幅" width="760">
</p>

<p align="center"><sub>交互式案例与 35B 评测结果：<a href="https://sage-evolve.github.io/">sage-evolve.github.io</a></sub></p>

</div>

## 项目概览

Sage Evolve 1.0 把大模型的后训练做成一个由黑盒动态观测驱动的自动化研究循环。给定能力目标后，Agent 会自行分析短板、设计对照实验、准备并校验训练数据、调用开源框架训练，最后验证效果。

- **模型与观测双循环**：固定基准作为稳定参照，Sage Atlas 维护动态能力矩阵持续暴露新的薄弱点。当模型在当前观测集上收益趋平时，观测循环自动扩展覆盖面、提高难度。评测更新与训练严格隔离，Agent 只接收黑盒评测反馈，避免刷榜过拟合。
- **实验记忆与技能复用**：每轮的假设、实验树、结果和踩坑记录都会落盘为结构化记忆，并在周期节点整理回可复用的领域 Skill。
- **35B 规模验证**：已在 35B 模型上跑完 13 项通用文本基准（长上下文、多文档推理、指令遵循、代码、翻译、写作等）。完整数据与交互式案例见[项目主页](https://sage-evolve.github.io/)。

<div align="center">

<img src="docs/assets/framework_overview.png" alt="Sage Evolve 架构图" width="760">

</div>

代码结构上，调度编排与领域执行相互独立：

| 模块 | 目录 | 职责 |
| --- | --- | --- |
| 编排引擎 | `src/core`、`src/execution`（`sage-evolve`） | 7-Stage 流水线、`state.json` 持久化、断点续跑与产物校验 |
| Harness 适配 | `src/harness` | 接入 `claude_code`、`codex`、`opencode`、`deepseek` 四个 CLI |
| 领域 Skill | `skills/<name>/SKILL.md`（共 10 个） | 公开数据获取、JSONL 校验、训练启动、自评测、规划与实验记忆维护 |
| 训练与评测后端 | `oss-sft-runner`、`oss-eval-runner` | 对接 5 个开源训练框架（`xtuner`、`verl`、`slime`、`miles`、`areal`）与自评测 |

## 最新动态

- **2026-12**：正式发布技术报告 [*Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation*](https://arxiv.org/abs/2612.24800)（`arXiv:2612.24800`）。
- **2026-12**：将 `xtuner`、`verl`、`slime`、`miles`、`areal` 五个开源训练后端统一收口到 [`skills/oss-sft-runner`](skills/oss-sft-runner/SKILL.md)。
- **2026-11**：支持 Claude Code、Codex、OpenCode、DeepSeek Harness 四种 Agent CLI，以及可选的 LLM Supervisor 诊断。

## 核心特性

- **黑盒动态观测**：仅依据黑盒评测反馈驱动模型进化，随收益饱和动态扩展能力覆盖与难度，测试集与训练严格隔离。
- **闭环实验树迭代**：自动化执行多轮 `诊断 → 规划 → 数据 → 训练 → 评测`，追踪单变量假设与父子实验谱系。
- **实验记忆与技能自进化**：跨轮次沉淀实验结果与失败归因，将验证有效的策略周期性提炼为可复用 Skill。
- **多 Harness 与多训练框架**：同一套自进化闭环无缝适配 4 种 Agent CLI（Claude Code、Codex、OpenCode、DeepSeek）与 5 个开源训练框架（XTuner、verl、slime、miles、AReaL）。

**开源范围说明**：受相关审核限制，当前仓库仅开放部分内容，并非完整版本。完整版本的后续开源计划将在确认后另行公布，感谢理解与关注。

## 任务案例

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/example-book-navigation.gif" alt="书籍导航与知识应用" width="100%"><br>
      <b>书籍导航与知识应用</b><br>
      <sub>在长篇教材目录中按需定位定理，并结合上下文写出完整证明。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/example-cross-doc-reasoning.gif" alt="跨文档整合与推理" width="100%"><br>
      <b>跨文档整合与推理</b><br>
      <sub>在 22 份长文档中交叉核对冲突表述，区分现行条款与待定提案。</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/assets/example-evolution-tree.gif" alt="迭代自进化轨迹" width="75%"><br>
      <b>迭代自进化轨迹</b><br>
      <sub>从 V00 初始基线（44.00%）出发，完整记录每轮策略改进、未获支持的假设、观测侧更新与技能沉淀过程。</sub>
    </td>
  </tr>
</table>

## 支持的后端

### 训练框架

通过 `inputs.training.framework` 支持 5 个开源训练框架（`xtuner`、`verl`、`slime`、`miles`、`areal`）。各框架环境配置与上游仓库见 [`docs/training-frameworks_zh.md`](docs/training-frameworks_zh.md)。

| 训练框架 | 支持 | 对应公开仓库 | 启动方式 | `campaign.json` 必填字段 | 示例模板 |
| --- | :---: | --- | --- | --- | --- |
| `xtuner`（默认） | ✅ | [InternLM/xtuner](https://github.com/InternLM/xtuner) | `torchrun` | `framework_root`（兼容 `xtuner_path`） | [`campaign.example.json`](examples/campaign.example.json) |
| `verl` | ✅ | [verl-project/verl](https://github.com/verl-project/verl) | `torchrun` | `framework_root` | [`campaign.verl.example.json`](examples/campaign.verl.example.json) |
| `slime` | ✅ | [THUDM/slime](https://github.com/THUDM/slime) + [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 作业内 Ray + Megatron | `framework_root`、`megatron_root`、`model_args_file`、`torch_dist_root` | [`campaign.slime.example.json`](examples/campaign.slime.example.json) |
| `miles` | ✅ | [radixark/miles](https://github.com/radixark/miles) + [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 作业内 Ray + Megatron | `framework_root`、`megatron_root`、`model_args_file`、`torch_dist_root` | [`campaign.miles.example.json`](examples/campaign.miles.example.json) |
| `areal` | ✅ | [areal-project/AReaL](https://github.com/areal-project/AReaL) | `AREAL_SPMD_MODE=1 torchrun` | `framework_root` | [`campaign.areal.example.json`](examples/campaign.areal.example.json) |

### Agent CLI

通过 `harness` 支持 4 种 Agent CLI（`claude_code`、`codex`、`opencode`、`deepseek`）。详细配置见 [`src/harness/`](src/harness/) 与 [`examples/README_zh.md`](examples/README_zh.md)。

| Agent Harness | 支持 | CLI 命令 | 配置与输出契约 | 适配实现 |
| --- | :---: | --- | --- | --- |
| `codex`（默认） | ✅ | `codex` | 原生 schema 约束、sandbox 与自动批准 | [`src/harness/codex.py`](src/harness/codex.py) |
| `claude_code` | ✅ | `claude` | 权限模式、自定义 `base_url` 与按 Stage 覆盖 | [`src/harness/claude_code.py`](src/harness/claude_code.py) |
| `opencode` | ✅ | `opencode` | `provider/model`、`--auto`、`final_output.json` 校验 | [`src/harness/opencode.py`](src/harness/opencode.py) |
| `deepseek` | ✅ | `dsh` | `--profile` / `--patch`（需 Node >= 24.9.0）、`final_output.json` 校验 | [`src/harness/deepseek.py`](src/harness/deepseek.py) |

## 快速开始

### 1. 安装

需要 Python >= 3.11，且 `PATH` 中装有至少一个支持的 Agent CLI（`claude`、`codex`、`opencode` 或 `dsh`）。`src/` 编排引擎只依赖 Python 标准库。

```bash
git clone https://github.com/InternLM/SageEvolve.git
cd SageEvolve

pip install -e .
sage-evolve --help
```

不想安装也可以直接在仓库根目录跑 `python3 -m src`。如果用到公开数据下载脚本，按需安装 `pip install -r skills/new-data-public-ingestion/requirements-data-pipeline.txt`。

### 2. 准备配置文件

把模板复制到 `experiments/` 目录（模板里的 `"skills_root": "../skills"` 相对路径正好可用），按本地路径改好模型、数据和训练框架字段。完整字段说明见 [`examples/README_zh.md`](examples/README_zh.md)。

```bash
mkdir -p experiments
# 默认是 xtuner 模板；另外还有 campaign.{verl,slime,miles,areal}.example.json
cp examples/campaign.example.json experiments/campaign.json
$EDITOR experiments/campaign.json

# 密钥只放环境变量或本地 secret 文件，不要写进 campaign JSON
export HF_TOKEN=<你的 HF Token>                                                 # 可选，下载 Hugging Face 数据
cp skills/oss-eval-runner/configs/secrets.json.example \
   skills/oss-eval-runner/configs/secrets.json                                  # 可选，自评测 API key
```

### 3. 启动运行

```bash
sage-evolve run --config experiments/campaign.json                                     # 跑单轮
sage-evolve run --config experiments/campaign.json --auto-advance --max-iterations 5   # 连续跑多轮
```

也可以在 `claude` / `codex` / `opencode` / `dsh` 会话里直接说：「运行 Sage Evolve pipeline，配置文件在 `<绝对路径>/experiments/campaign.json`」。

### 4. 状态查看、续跑与专家介入

```bash
sage-evolve status --config experiments/campaign.json
sage-evolve expert-note --config experiments/campaign.json --message "下一轮数据接入聚焦多文档综合推理。"
```

运行状态记在 `<iteration_root>/state.json`，中断后直接重跑 `sage-evolve run`（按需加 `--watch`、`--retry-blocked` 或 `--retry-failed`）即可续跑。完整说明见 [`docs/startup-guide_zh.md`](docs/startup-guide_zh.md)。

## 仓库结构

```text
src/        编排引擎（core / harness / execution / monitoring / interaction）
skills/     10 个领域 Skill（SKILL.md + scripts/ + references/）
examples/   5 个训练框架的配置模板、字段说明与 Stage 说明
script/     Stage 放行与 preflight 检查脚本
docs/       中英双语上手指南、训练框架环境配置与图示
```

## 文档

| 主题 | 文档 | 说明 |
| --- | --- | --- |
| 上手指南 | [`docs/startup-guide_zh.md`](docs/startup-guide_zh.md) | 安装、配置、启动与恢复（[English](docs/startup-guide.md)） |
| 训练框架环境 | [`docs/training-frameworks_zh.md`](docs/training-frameworks_zh.md) | 5 个开源训练框架的环境要求与公开仓库映射（[English](docs/training-frameworks.md)） |
| 配置说明 | [`examples/README_zh.md`](examples/README_zh.md) | campaign JSON 全部字段与校验规则（[English](examples/README.md)） |

## 参与贡献与协议

欢迎提 Issue 和 PR，贡献说明见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。本仓库采用 [Apache License 2.0](LICENSE)，上游训练框架、基座模型及数据集遵循各自协议。

## 引用

```bibtex
@article{cheng2026sageevolve,
  title={Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation},
  author={Cheng, Guangran and Fang, Youqing and Hu, Xincong and Kong, Lingkai and Shen, Xintian and Sun, Hanyu and Sun, Yanan and Tang, Yinhao and Wu, Yue and Xu, Yicheng and Yang, Lin and Zhang, Zhuo and Zhang, Qi},
  journal={arXiv preprint arXiv:2612.24800},
  year={2026},
  url={https://arxiv.org/abs/2612.24800}
}
```
