<div align="center">

<h1 align="center">Sage Evolve</h1>

<p align="center"><strong>A Self-Evolving Framework Driven by Blackbox Dynamic Observation</strong></p>

<p align="center">An automated post-training loop where agents run <code>diagnosis → planning → data construction → training → evaluation</code> to improve models, evaluation suites, and research skills across iterations.</p>

<p align="center">
  <a href="https://sage-evolve.github.io/"><img src="https://img.shields.io/badge/Project-Website-00866F?style=flat&amp;labelColor=4B5563" alt="Project Website"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.24800"><img src="https://img.shields.io/badge/arXiv-2612.24800-B31B1B?style=flat&amp;labelColor=4B5563" alt="arXiv Paper"></a>&nbsp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-6B7280?style=flat&amp;logo=python&amp;logoColor=FFD43B&amp;labelColor=4B5563" alt="Python 3.11+"></a>&nbsp;
  <a href="docs/training-frameworks.md"><img src="https://img.shields.io/badge/Training%20Backends-5%20(XTuner%20%7C%20verl%20%7C%20slime%20%7C%20miles%20%7C%20AReaL)-00866F?style=flat&amp;labelColor=4B5563" alt="5 Training Backends"></a>&nbsp;
  <a href="src/harness/"><img src="https://img.shields.io/badge/Harnesses-4%20(Claude%20%7C%20Codex%20%7C%20OpenCode%20%7C%20DeepSeek)-00866F?style=flat&amp;labelColor=4B5563" alt="4 Agent Harnesses"></a>&nbsp;
  <a href="skills/"><img src="https://img.shields.io/badge/Domain%20Skills-10-00866F?style=flat&amp;labelColor=4B5563" alt="10 Domain Skills"></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0 License"></a>
</p>

<p align="center">
  <a href="https://sage-evolve.github.io/">Project Page</a> ·
  <a href="https://arxiv.org/abs/2612.24800">Paper</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#features">Features</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#supported-backends">Backends</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/sageevolve-banner.gif" alt="Sage Evolve cover banner" width="760">
</p>

<p align="center"><sub>Interactive demos and 35B benchmark results: <a href="https://sage-evolve.github.io/">sage-evolve.github.io</a></sub></p>

</div>

## Overview

Sage Evolve 1.0 turns post-training into an automated research loop driven by black-box dynamic observation. Given a target capability, research agents diagnose failure modes, propose a controlled experiment, ingest and validate training data, run training on open-source trainers, and evaluate the resulting checkpoint.

- **Dual-loop co-evolution**: Fixed benchmarks give a stable baseline, while Sage Atlas maintains a dynamic capability matrix to surface new weak spots. Once gains flatten on the current set, the observation loop expands coverage and raises difficulty. Test sets stay isolated from training; agents only see black-box evaluation feedback.
- **Persistent memory and skills**: Hypotheses, experiment trees, outcomes, and operational fixes are written to disk after each round and periodically distilled back into reusable skills.
- **35B-scale results**: Tested on 35B post-training across 13 text benchmarks (long-context understanding, multi-document reasoning, instruction following, coding, translation, and writing). See the [Project Page](https://sage-evolve.github.io/) for full numbers and interactive traces.

<div align="center">

<img src="docs/assets/framework_overview.png" alt="Sage Evolve architecture" width="760">

</div>

In code, orchestration is kept separate from domain scripts:

| Component | Location | Responsibility |
| --- | --- | --- |
| Engine | `src/core`, `src/execution` (`sage-evolve`) | 7-stage pipeline, `state.json` persistence, resume, and artifact checks |
| Harnesses | `src/harness` | Adapters for `claude_code`, `codex`, `opencode`, and `deepseek` |
| Skills | `skills/<name>/SKILL.md` (10 skills) | Data ingestion, JSONL validation, training launch, evaluation, planning, and experiment memory |
| Backends | `oss-sft-runner`, `oss-eval-runner` | Wrappers for 5 training frameworks (`xtuner`, `verl`, `slime`, `miles`, `areal`) and self-eval |

## News

- **2026-12**: Released our technical report, [*Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation*](https://arxiv.org/abs/2612.24800) (`arXiv:2612.24800`).
- **2026-12**: Unified all 5 open-source training frameworks (`xtuner`, `verl`, `slime`, `miles`, `areal`) under [`skills/oss-sft-runner`](skills/oss-sft-runner/SKILL.md).
- **2026-11**: Added support for 4 Agent CLIs (Claude Code, Codex, OpenCode, DeepSeek Harness) and an optional LLM Supervisor.

## Features

- **Black-box dynamic observation**: Evolves models purely from black-box evaluation signals, dynamically expanding coverage and difficulty while isolating test sets from training.
- **Closed-loop experiment tree**: Automates multi-round `diagnosis → planning → data → training → evaluation`, tracking single-variable hypotheses and parent-child lineage.
- **Memory & skill evolution**: Persists experiment outcomes and failure diagnoses across rounds, distilling verified strategies into reusable skills.
- **Multi-harness & multi-trainer**: Runs the same evolution loop across 4 Agent CLIs (Claude Code, Codex, OpenCode, DeepSeek) and 5 open-source training frameworks (XTuner, verl, slime, miles, AReaL).

**Release Notice**: Due to ongoing review restrictions, this repository currently contains a partial release rather than the full version. Plans for releasing the complete version will be announced at a later date. Thank you for your understanding and interest.

## Examples

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/example-book-navigation.gif" alt="Textbook navigation and knowledge application on lattice random walks" width="100%"><br>
      <b>Textbook navigation &amp; knowledge application</b><br>
      <sub>Navigates a multi-chapter textbook on demand, looks up relevant theorems, and puts together a complete proof.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/example-cross-doc-reasoning.gif" alt="Cross-document integration and reasoning across 22 documents" width="100%"><br>
      <b>Cross-document integration &amp; reasoning</b><br>
      <sub>Cross-checks conflicting claims across 22 long documents, verifying scope and separating enacted rules from proposals.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/assets/example-evolution-tree.gif" alt="Iterative self-evolution trajectory" width="75%"><br>
      <b>Iterative self-evolution trajectory</b><br>
      <sub>Tracks multi-round experiment trees from the V00 baseline (44.00%), recording verified gains, unsupported hypotheses, observation updates, and distilled skills.</sub>
    </td>
  </tr>
</table>

## Supported Backends

### Training Frameworks

Supports 5 open-source training frameworks via `inputs.training.framework` (`xtuner`, `verl`, `slime`, `miles`, `areal`). See [`docs/training-frameworks.md`](docs/training-frameworks.md) for environment setup and upstream repositories.

| Training Framework | Supported | Upstream Repo | Launcher | Required Config Fields | Template |
| --- | :---: | --- | --- | --- | --- |
| `xtuner` (default) | ✅ | [InternLM/xtuner](https://github.com/InternLM/xtuner) | `torchrun` | `framework_root` (or `xtuner_path`) | [`campaign.example.json`](examples/campaign.example.json) |
| `verl` | ✅ | [verl-project/verl](https://github.com/verl-project/verl) | `torchrun` | `framework_root` | [`campaign.verl.example.json`](examples/campaign.verl.example.json) |
| `slime` | ✅ | [THUDM/slime](https://github.com/THUDM/slime) + [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | in-run Ray + Megatron | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | [`campaign.slime.example.json`](examples/campaign.slime.example.json) |
| `miles` | ✅ | [radixark/miles](https://github.com/radixark/miles) + [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | in-run Ray + Megatron | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | [`campaign.miles.example.json`](examples/campaign.miles.example.json) |
| `areal` | ✅ | [areal-project/AReaL](https://github.com/areal-project/AReaL) | `AREAL_SPMD_MODE=1 torchrun` | `framework_root` | [`campaign.areal.example.json`](examples/campaign.areal.example.json) |

### Agent CLIs

Supports 4 Agent CLIs via `harness` (`claude_code`, `codex`, `opencode`, `deepseek`). See [`src/harness/`](src/harness/) and [`examples/README.md`](examples/README.md) for full configuration options.

| Agent Harness | Supported | CLI Binary | Config &amp; Output Contract | Adapter |
| --- | :---: | --- | --- | --- |
| `codex` (default) | ✅ | `codex` | Native schema output, sandbox &amp; auto-approve | [`src/harness/codex.py`](src/harness/codex.py) |
| `claude_code` | ✅ | `claude` | Permission modes, custom `base_url` &amp; per-stage overrides | [`src/harness/claude_code.py`](src/harness/claude_code.py) |
| `opencode` | ✅ | `opencode` | `provider/model`, `--auto`, `final_output.json` validation | [`src/harness/opencode.py`](src/harness/opencode.py) |
| `deepseek` | ✅ | `dsh` | `--profile` / `--patch` (Node >= 24.9.0), `final_output.json` validation | [`src/harness/deepseek.py`](src/harness/deepseek.py) |

## Quick Start

### 1. Install

Requires Python >= 3.11 and at least one supported Agent CLI (`claude`, `codex`, `opencode`, or `dsh`) in `PATH`. The engine under `src/` uses only the Python standard library.

```bash
git clone https://github.com/InternLM/SageEvolve.git
cd SageEvolve

pip install -e .
sage-evolve --help
```

You can also run `python3 -m src` from the repo root without installing. If you use public dataset ingestion, install its optional dependencies with `pip install -r skills/new-data-public-ingestion/requirements-data-pipeline.txt`.

### 2. Write a campaign config

Copy a framework template into `experiments/` (so the relative `skills_root: "../skills"` resolves cleanly) and fill in your local paths. Full schema: [`examples/README.md`](examples/README.md).

```bash
mkdir -p experiments
# Default template is xtuner; see also campaign.{verl,slime,miles,areal}.example.json
cp examples/campaign.example.json experiments/campaign.json
$EDITOR experiments/campaign.json

# Keep credentials in env vars or gitignored local files, never in campaign JSON
export HF_TOKEN=<your_hf_token>                                                # optional, for HF downloads
cp skills/oss-eval-runner/configs/secrets.json.example \
   skills/oss-eval-runner/configs/secrets.json                                 # optional, for self-eval
```

### 3. Run the pipeline

```bash
sage-evolve run --config experiments/campaign.json                                     # single iteration
sage-evolve run --config experiments/campaign.json --auto-advance --max-iterations 5   # multiple iterations
```

Or run it from an interactive `claude` / `codex` / `opencode` / `dsh` session: *"Run the Sage Evolve pipeline with config `/abs/path/to/experiments/campaign.json`"*.

### 4. Status, resume, and expert interrupts

```bash
sage-evolve status --config experiments/campaign.json
sage-evolve expert-note --config experiments/campaign.json --message "Focus next round on multi-doc reasoning."
```

Progress is persisted in `<iteration_root>/state.json`; re-run `sage-evolve run` (with `--watch`, `--retry-blocked`, or `--retry-failed`) to resume. See [`docs/startup-guide.md`](docs/startup-guide.md) for the full walkthrough.

## Repository Layout

```text
src/        Orchestration engine (core / harness / execution / monitoring / interaction)
skills/     10 modular skills (SKILL.md + scripts/ + references/)
examples/   Campaign templates for all 5 training frameworks, schema docs, and stage reference
script/     Stage gate and preflight helpers
docs/       Bilingual startup guide, training framework setup guides, and figures
```

## Documentation

| Topic | Doc | Notes |
| --- | --- | --- |
| Startup guide | [`docs/startup-guide.md`](docs/startup-guide.md) | Setup, config, running, and recovery ([简体中文](docs/startup-guide_zh.md)) |
| Training frameworks | [`docs/training-frameworks.md`](docs/training-frameworks.md) | Environment setup & upstream repos for all 5 trainers ([简体中文](docs/training-frameworks_zh.md)) |
| Config schema | [`examples/README.md`](examples/README.md) | Campaign JSON fields and validation rules ([简体中文](examples/README_zh.md)) |

## Contributing & License

Pull requests are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Released under the [Apache License 2.0](LICENSE); upstream frameworks, base models, and datasets follow their own licenses.

## Citation

```bibtex
@article{cheng2026sageevolve,
  title={Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation},
  author={Cheng, Guangran and Fang, Youqing and Hu, Xincong and Kong, Lingkai and Shen, Xintian and Sun, Hanyu and Sun, Yanan and Tang, Yinhao and Wu, Yue and Xu, Yicheng and Yang, Lin and Zhang, Zhuo and Zhang, Qi},
  journal={arXiv preprint arXiv:2612.24800},
  year={2026},
  url={https://arxiv.org/abs/2612.24800}
}
```
