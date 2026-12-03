# Training Frameworks & Environment Setup

[English](training-frameworks.md) · [简体中文](training-frameworks_zh.md)

The `sft_runner` stage supports five open-source training frameworks through [`oss-sft-runner`](../skills/oss-sft-runner/SKILL.md). Sage Evolve itself has no ML runtime dependencies: set up each trainer following its upstream repository, then point `inputs.training` in `campaign.json` to the local checkout and Python environment.

## Upstream repositories

| `inputs.training.framework` | Upstream repo | Launcher | Required config fields | Example |
| --- | --- | --- | --- | --- |
| `xtuner` (default) | [InternLM/xtuner](https://github.com/InternLM/xtuner) | `torchrun` | `framework_root` (or `xtuner_path`), optional `config_template` / `meta_template` | [`campaign.example.json`](../examples/campaign.example.json) |
| `verl` | [verl-project/verl](https://github.com/verl-project/verl) | `torchrun` | `framework_root` | [`campaign.verl.example.json`](../examples/campaign.verl.example.json) |
| `slime` | [THUDM/slime](https://github.com/THUDM/slime)<br>+ [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | in-run Ray + Megatron | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | [`campaign.slime.example.json`](../examples/campaign.slime.example.json) |
| `miles` | [radixark/miles](https://github.com/radixark/miles)<br>+ [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | in-run Ray + Megatron | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | [`campaign.miles.example.json`](../examples/campaign.miles.example.json) |
| `areal` | [areal-project/AReaL](https://github.com/areal-project/AReaL) | `AREAL_SPMD_MODE=1 torchrun` | `framework_root` | [`campaign.areal.example.json`](../examples/campaign.areal.example.json) |

## General setup & environment activation

All five backends expect Linux with NVIDIA GPUs and a CUDA / NCCL stack matching the upstream framework. For multi-node jobs, nodes need network access to `MASTER_ADDR:MASTER_PORT` and shared storage for models, datasets, and checkpoints.

Because these frameworks pin conflicting versions of PyTorch, FlashAttention, TransformerEngine, and Ray, keep each one in its own venv, conda env, or Docker image. Set `venv_activate` or `conda_env` in `inputs.training` and `launch_oss_sft.sh` will activate it before starting training (omit both if you already run inside the target container):

```jsonc
"training": {
  "framework": "verl",
  "framework_root": "/abs/path/to/verl",
  "venv_activate": "/abs/path/to/verl-venv/bin/activate",
  // Or conda:
  // "conda_sh": "/abs/path/to/miniconda3/etc/profile.d/conda.sh",
  // "conda_env": "verl",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

## Framework details

### XTuner (`xtuner`)

Follow [InternLM/xtuner](https://github.com/InternLM/xtuner) to install XTuner (v1 FSDP or v0) with PyTorch, CUDA, `torchrun`, `transformers`, and `safetensors`. XTuner reads validated JSONL shards directly via `train_meta.json` or `train_config.py`, so no format conversion is needed.

```json
"training": {
  "framework": "xtuner",
  "framework_root": "/abs/path/to/xtuner",
  "config_template": "/abs/path/to/compatible-train-config.py",
  "meta_template": "/abs/path/to/train-meta-template.json",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

Sanity check:

```bash
python3 -c "import torch, xtuner; print(torch.cuda.device_count(), xtuner.__file__)"
ls /abs/path/to/xtuner/xtuner/v1/train/cli/sft.py /abs/path/to/xtuner/xtuner/tools/train.py 2>/dev/null
```

Backend notes: [`skills/oss-sft-runner/references/xtuner.md`](../skills/oss-sft-runner/references/xtuner.md).

### verl (`verl`)

Follow [verl-project/verl](https://github.com/verl-project/verl) (formerly `volcengine/verl`) or use its official Docker image. You need PyTorch + CUDA, `torchrun`, FlashAttention 2 (for `use_remove_padding=True`), `hydra-core`, `omegaconf`, `transformers`, `safetensors`, plus `pyarrow` / `pandas` for converting JSONL to Parquet. Training launches `verl.trainer.sft_trainer` (or legacy `fsdp_sft_trainer`) via `torchrun`, so no external Ray cluster is needed.

```json
"training": {
  "framework": "verl",
  "framework_root": "/abs/path/to/verl",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

Sanity check:

```bash
python3 -c "import torch, pyarrow, verl; print(torch.cuda.device_count(), verl.__file__)"
ls /abs/path/to/verl/verl/trainer/sft_trainer.py /abs/path/to/verl/verl/trainer/fsdp_sft_trainer.py 2>/dev/null
```

Backend notes: [`skills/oss-sft-runner/references/verl.md`](../skills/oss-sft-runner/references/verl.md).

### slime (`slime`)

Follow [THUDM/slime](https://github.com/THUDM/slime) (using its official Docker image is the easiest path) and check out the compatible commit of [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) listed in slime's Dockerfile/README. The environment needs PyTorch + CUDA, TransformerEngine, FlashAttention, Megatron-LM dependencies, and the `ray` CLI.

`run_slime_sft.sh` starts and stops a temporary Ray cluster inside the job — do not point it at an external Ray cluster. `torch_dist_root` must be writable; it caches the HF-to-Megatron conversion from `tools/convert_hf_to_torch_dist.py`.

```json
"training": {
  "framework": "slime",
  "framework_root": "/abs/path/to/slime",
  "megatron_root": "/abs/path/to/Megatron-LM",
  "model_args_file": "/abs/path/to/slime/scripts/models/qwen3-4B.sh",
  "torch_dist_root": "/abs/path/to/writable/torch_dist",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

Sanity check:

```bash
command -v ray && python3 -c "import torch, megatron, slime; print(torch.cuda.device_count())"
ls /abs/path/to/slime/train.py /abs/path/to/slime/tools/convert_hf_to_torch_dist.py
```

Backend notes: [`skills/oss-sft-runner/references/slime.md`](../skills/oss-sft-runner/references/slime.md).

### miles (`miles`)

Follow [radixark/miles](https://github.com/radixark/miles) and its pinned commit of [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM). The dependency stack matches `slime` (PyTorch + CUDA, TransformerEngine, Megatron-LM, `ray`), with two surface differences: `model_args_file` is a Python module (`miles/scripts/models/<model>.py` exposing `model_args()`) rather than a shell script, and training runs via `train_async.py` without needing an SGLang server.

```json
"training": {
  "framework": "miles",
  "framework_root": "/abs/path/to/miles",
  "megatron_root": "/abs/path/to/Megatron-LM",
  "model_args_file": "/abs/path/to/miles/scripts/models/qwen3_4b.py",
  "torch_dist_root": "/abs/path/to/writable/torch_dist",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

Sanity check:

```bash
command -v ray && python3 -c "import torch, megatron, miles; print(torch.cuda.device_count())"
ls /abs/path/to/miles/train_async.py /abs/path/to/miles/tools/convert_hf_to_torch_dist.py
```

Backend notes: [`skills/oss-sft-runner/references/miles.md`](../skills/oss-sft-runner/references/miles.md).

### AReaL (`areal`)

Follow [areal-project/AReaL](https://github.com/areal-project/AReaL) (formerly `inclusionAI/AReaL`) or its official Docker image. You need PyTorch + CUDA, `torchrun`, FlashAttention 2, `omegaconf`, `transformers`, `safetensors`, and Hugging Face `datasets` (used to pre-tokenize JSONL into an Arrow directory loaded via `load_from_disk()`). `oss-sft-runner` runs AReaL in SPMD + `torchrun` mode (`AREAL_SPMD_MODE=1`, `scheduler.type=null`), with no external Ray/Slurm controller.

```json
"training": {
  "framework": "areal",
  "framework_root": "/abs/path/to/AReaL",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

Sanity check:

```bash
python3 -c "import torch, datasets, areal; print(torch.cuda.device_count(), areal.__file__)"
ls /abs/path/to/AReaL/areal/trainer/sft_trainer.py /abs/path/to/AReaL/areal/utils/saver.py
```

Backend notes: [`skills/oss-sft-runner/references/areal.md`](../skills/oss-sft-runner/references/areal.md).

## Adding another framework

See [`skills/oss-sft-runner/references/backend-contract.md`](../skills/oss-sft-runner/references/backend-contract.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md). Adding a backend touches four places: `TRAINING_FRAMEWORK_SKILLS` in `src/core/stages.py`, config/preflight checks in `src/core/config.py` and `script/stage_preflight.py`, a reference doc plus scripts under `skills/oss-sft-runner/`, and an example template under `examples/`.
