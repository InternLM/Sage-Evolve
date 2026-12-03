# XTuner SFT backend

Pin the exact entrypoint and config schema against `inputs.training.framework_root`
(or legacy `inputs.training.xtuner_path`) before generating launch files.

## 1. Surface identity

| | XTuner v1 (FSDP/native CLI) | XTuner v0 / MMEngine |
| --- | --- | --- |
| Entrypoint | `xtuner.v1.train.cli.sft` (module) or `xtuner/v1/train/cli/sft.py` | `xtuner/tools/train.py` |
| Config flag | `--config` (verify with `--help`) | positional `<config_file>` |
| Launcher | `torchrun` via `templates/run_xtuner_sft.sh` | same `torchrun` |
| Config files | `configs/train_config.py` + optional `metas/train_meta.json` + optional `configs/xtuner_sft.args` | same |
| Native HF output | `hf-<step>` under `work_dir` | `hf-<step>` under `work_dir` |

```bash
ls "${XTUNER_ROOT}/xtuner/v1/train/cli/sft.py" "${XTUNER_ROOT}/xtuner/tools/train.py" 2>/dev/null
git -C "${XTUNER_ROOT}" rev-parse HEAD 2>/dev/null
```

## 2. Data contract

XTuner reads validated JSONL shards directly through `iter_NNN/metas/train_meta.json`
(copied and patched from `inputs.training.meta_template`, or configured directly
in `configs/train_config.py`):

- Point `train_meta.json` only at the exact ordered immutable JSONL shard paths
  in `results/data_recipe.json`. Never edit templates in place.
- Confirm the chat/prompt template in `train_config.py` matches how
  `assistant.reasoning_content` and per-turn `loss` masks were validated.

## 3. Launch spec template

`configs/xtuner_sft.env`:

```bash
XTUNER_ROOT=/path/to/xtuner
XTUNER_ENTRYPOINT=xtuner.v1.train.cli.sft
XTUNER_CONFIG_FLAG=--config
XTUNER_CONFIG_FILE=/path/to/experiments/campaign/iter_001/configs/train_config.py
XTUNER_META_FILE=/path/to/experiments/campaign/iter_001/metas/train_meta.json
TRAIN_WORK_DIR=/path/to/experiments/campaign/iter_001/checkpoints
BASE_MODEL_PATH=/path/to/base-model
EXPORT_SCRIPT=/path/to/experiments/campaign/iter_001/scripts/export_xtuner_hf_checkpoint.py
EXPORT_HF=1
EXPORT_STEPS=all
EXPORT_EOS_TOKEN_IDS=
EXPORT_PAD_TOKEN_ID=
MASTER_PORT=29500
GPUS_PER_NODE=8
```

`configs/xtuner_sft.args`: optional extra CLI flags (comments-only when all
settings live in `configs/train_config.py`).

## 4. HF checkpoint export & weight/config adjustment

`run_xtuner_sft.sh` runs `export_xtuner_hf_checkpoint.py` on `NODE_RANK == 0`
after training exits 0:

- Discovers all non-hidden `hf-<step>` directories under `TRAIN_WORK_DIR`.
- Back-fills missing `config.json` / tokenizer files from `BASE_MODEL_PATH`.
- Synthesizes `model.safetensors.index.json` for single-file safetensors saves.
- Writes `generation_config.json` atomically from `EXPORT_EOS_TOKEN_IDS` /
  `EXPORT_PAD_TOKEN_ID` (required when a Base checkpoint's `eos_token_id`
  differs from the supervised chat turn terminator).
- Validates against `LightweightTrainMonitor`'s contract (fatal on failure).
