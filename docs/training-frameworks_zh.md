# 训练框架环境配置与公开仓库映射

[English](training-frameworks.md) · [简体中文](training-frameworks_zh.md)

`sft_runner` 阶段通过 [`oss-sft-runner`](../skills/oss-sft-runner/SKILL.md) 接入 5 个开源训练框架。Sage Evolve 自身不带深度学习运行时依赖：按对应公开仓库的说明配好本机环境（或拉官方镜像），再在 `campaign.json` 的 `inputs.training` 里把代码路径和 Python 环境指过去就能跑。

## 公开仓库映射

| `inputs.training.framework` | 对应公开仓库 | 启动方式 | `campaign.json` 必填字段 | 示例模板 |
| --- | --- | --- | --- | --- |
| `xtuner`（默认） | [InternLM/xtuner](https://github.com/InternLM/xtuner) | `torchrun` | `framework_root`（兼容 `xtuner_path`），可选 `config_template` / `meta_template` | [`campaign.example.json`](../examples/campaign.example.json) |
| `verl` | [verl-project/verl](https://github.com/verl-project/verl) | `torchrun` | `framework_root` | [`campaign.verl.example.json`](../examples/campaign.verl.example.json) |
| `slime` | [THUDM/slime](https://github.com/THUDM/slime)<br>+ [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 作业内 Ray + Megatron | `framework_root`、`megatron_root`、`model_args_file`、`torch_dist_root` | [`campaign.slime.example.json`](../examples/campaign.slime.example.json) |
| `miles` | [radixark/miles](https://github.com/radixark/miles)<br>+ [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 作业内 Ray + Megatron | `framework_root`、`megatron_root`、`model_args_file`、`torch_dist_root` | [`campaign.miles.example.json`](../examples/campaign.miles.example.json) |
| `areal` | [areal-project/AReaL](https://github.com/areal-project/AReaL) | `AREAL_SPMD_MODE=1 torchrun` | `framework_root` | [`campaign.areal.example.json`](../examples/campaign.areal.example.json) |

## 通用环境与虚拟环境激活

5 个后端都需要 Linux + NVIDIA GPU，CUDA / NCCL 版本以上游框架要求为准。多机训练时节点间需连通 `MASTER_ADDR:MASTER_PORT`，并挂载共享目录存放模型、数据和 checkpoint。

各框架依赖的 PyTorch、FlashAttention、TransformerEngine、Ray 版本经常互相冲突，建议各自用独立的 venv / conda 环境或官方 Docker 镜像。在 `inputs.training` 里配好 `venv_activate` 或 `conda_env`，`launch_oss_sft.sh` 会在训练前自动激活（已经在目标容器里跑的话可以都不填）：

```jsonc
"training": {
  "framework": "verl",
  "framework_root": "/abs/path/to/verl",
  "venv_activate": "/abs/path/to/verl-venv/bin/activate",
  // 或使用 conda：
  // "conda_sh": "/abs/path/to/miniconda3/etc/profile.d/conda.sh",
  // "conda_env": "verl",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

## 各框架具体要求

### XTuner (`xtuner`)

按 [InternLM/xtuner](https://github.com/InternLM/xtuner) 的文档安装（v1 FSDP 或 v0 均可），环境需要 PyTorch + CUDA、`torchrun`、`transformers`、`safetensors` 和可导入的 `xtuner`。XTuner 直接通过 `train_meta.json` 或 `train_config.py` 读取校验后的 JSONL，不需要转换数据格式。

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

自检：

```bash
python3 -c "import torch, xtuner; print(torch.cuda.device_count(), xtuner.__file__)"
ls /abs/path/to/xtuner/xtuner/v1/train/cli/sft.py /abs/path/to/xtuner/xtuner/tools/train.py 2>/dev/null
```

后端说明：[`skills/oss-sft-runner/references/xtuner.md`](../skills/oss-sft-runner/references/xtuner.md)。

### verl (`verl`)

按 [verl-project/verl](https://github.com/verl-project/verl)（原 `volcengine/verl`）的安装文档或官方 Docker 镜像配置。环境需要 PyTorch + CUDA、`torchrun`、FlashAttention 2（开 `use_remove_padding=True` 时必需）、`hydra-core`、`omegaconf`、`transformers`、`safetensors`，以及转换 Parquet 所需的 `pyarrow` / `pandas`。训练直接用 `torchrun` 拉起 `verl.trainer.sft_trainer`（或旧版 `fsdp_sft_trainer`），不需要外部 Ray 集群。

```json
"training": {
  "framework": "verl",
  "framework_root": "/abs/path/to/verl",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

自检：

```bash
python3 -c "import torch, pyarrow, verl; print(torch.cuda.device_count(), verl.__file__)"
ls /abs/path/to/verl/verl/trainer/sft_trainer.py /abs/path/to/verl/verl/trainer/fsdp_sft_trainer.py 2>/dev/null
```

后端说明：[`skills/oss-sft-runner/references/verl.md`](../skills/oss-sft-runner/references/verl.md)。

### slime (`slime`)

直接用 [THUDM/slime](https://github.com/THUDM/slime) 的官方 Docker 镜像最省事；手动配的话按其 Dockerfile / README 检出对应版本的 [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)，并装好 PyTorch + CUDA、TransformerEngine、FlashAttention、Megatron 依赖和 `ray`。

`run_slime_sft.sh` 会在作业里自动启停临时 Ray 集群，不要提交到外部 Ray。`torch_dist_root` 必须可写，用来缓存 `tools/convert_hf_to_torch_dist.py` 的权重转换结果。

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

自检：

```bash
command -v ray && python3 -c "import torch, megatron, slime; print(torch.cuda.device_count())"
ls /abs/path/to/slime/train.py /abs/path/to/slime/tools/convert_hf_to_torch_dist.py
```

后端说明：[`skills/oss-sft-runner/references/slime.md`](../skills/oss-sft-runner/references/slime.md)。

### miles (`miles`)

按 [radixark/miles](https://github.com/radixark/miles) 的官方镜像或文档配环境，同时检出其指定的 [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 版本。依赖栈和 `slime` 基本一致（PyTorch + CUDA、TransformerEngine、Megatron、`ray`），区别只有两点：`model_args_file` 是 Python 文件（`miles/scripts/models/<model>.py`，导出 `model_args()`）而不是 `.sh`；训练入口固定用 `train_async.py`，跑训练不需要 SGLang。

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

自检：

```bash
command -v ray && python3 -c "import torch, megatron, miles; print(torch.cuda.device_count())"
ls /abs/path/to/miles/train_async.py /abs/path/to/miles/tools/convert_hf_to_torch_dist.py
```

后端说明：[`skills/oss-sft-runner/references/miles.md`](../skills/oss-sft-runner/references/miles.md)。

### AReaL (`areal`)

按 [areal-project/AReaL](https://github.com/areal-project/AReaL)（原 `inclusionAI/AReaL`）的官方镜像或文档安装。环境需要 PyTorch + CUDA、`torchrun`、FlashAttention 2、`omegaconf`、`transformers`、`safetensors` 和 Hugging Face `datasets`（用来把 JSONL 预 tokenize 成 Arrow 目录，供 `load_from_disk()` 读取）。`oss-sft-runner` 用 SPMD + `torchrun` 模式运行（`AREAL_SPMD_MODE=1`、`scheduler.type=null`），不需要外部 Ray/Slurm。

```json
"training": {
  "framework": "areal",
  "framework_root": "/abs/path/to/AReaL",
  "gpus_per_node": 8,
  "num_nodes": 1
}
```

自检：

```bash
python3 -c "import torch, datasets, areal; print(torch.cuda.device_count(), areal.__file__)"
ls /abs/path/to/AReaL/areal/trainer/sft_trainer.py /abs/path/to/AReaL/areal/utils/saver.py
```

后端说明：[`skills/oss-sft-runner/references/areal.md`](../skills/oss-sft-runner/references/areal.md)。

## 接入其他训练框架

参考 [`skills/oss-sft-runner/references/backend-contract.md`](../skills/oss-sft-runner/references/backend-contract.md) 和 [`CONTRIBUTING.md`](../CONTRIBUTING.md)，新增后端主要改四处：`src/core/stages.py` 里的 `TRAINING_FRAMEWORK_SKILLS`、`src/core/config.py` 与 `script/stage_preflight.py` 的路径校验、`skills/oss-sft-runner/` 下的参考文档和脚本，以及 `examples/` 下的配置模板。
