# slime SFT backend

Pin the surface against `inputs.training.framework_root` and
`inputs.training.megatron_root` before generating launch files. slime is a
**Ray application over Megatron-LM** where SFT replays supervised conversations
through `slime.rollout.sft_rollout.generate_rollout`.

## 1. Surface identity

| | Value | Location |
| --- | --- | --- |
| Entrypoint | `train.py` (submitted via `ray job submit` to an in-run Ray cluster) | repo root |
| Model definition | `MODEL_ARGS=(...)` bash array (`configs/slime_model.sh`) | `scripts/models/<model>.sh` |
| SFT rollout | `slime.rollout.sft_rollout.generate_rollout` | `slime/rollout/sft_rollout.py` |
| Loss mask families | `qwen`, `qwen3`, `qwen3_5`, `distill_qwen` | `slime/utils/mask_utils.py` |
| Base-model conversion | `tools/convert_hf_to_torch_dist.py` (cached under `TORCH_DIST_ROOT`) | `tools/` |
| Native HF export | `--save-hf <work_dir>/.slime-hf-export/rollout_{rollout_id}` | `slime/backends/megatron_utils/hf_checkpoint_saver.py` |

```bash
ls "${SLIME_ROOT}/train.py" "${SLIME_ROOT}/tools/convert_hf_to_torch_dist.py" "${SLIME_ROOT}/slime/rollout/sft_rollout.py"
git -C "${SLIME_ROOT}" rev-parse HEAD && git -C "${MEGATRON_ROOT}" rev-parse HEAD
```

**Rejected surfaces**: never submit to an external Ray cluster and never run
`train.py` under `torchrun`. `templates/run_slime_sft.sh` starts and stops an in-run Ray cluster.

Pass the converter's absolute training JSONL path to `--prompt-data` and its
manifest path to `RECIPE_MANIFEST` in `configs/slime_sft.env`.

## 2. Data contract

Convert the frozen JSONL recipe (copy `recipe_common.py` alongside `jsonl_to_slime_jsonl.py`):

```bash
python3 "${ITERATION_DIR}/scripts/jsonl_to_slime_jsonl.py" \
  --loss-mask-type qwen3 \
  --input /path/to/recipe/shard-00000.jsonl \
  --source-manifest "${ITERATION_DIR}/results/data_recipe.json" \
  --output "${ITERATION_DIR}/data/train.jsonl" \
  --manifest "${ITERATION_DIR}/data/train_jsonl_manifest.json" \
  --reasoning-mode inline_think \
  --tokenizer /path/to/base-model \
  --max-length 40960 \
  --on-overlong block \
  --rollout-batch-size 32 \
  --on-dropped-tail report
```

- Never pass `--apply-chat-template`: `sft_rollout` needs the raw message list.
- Per-turn `loss: false` maps to `step_loss_mask: 0` (subtract-only; fully masked
  rows block). `qwen3_5` blocks on control tokens; `distill_qwen` requires a
  single user+assistant pair.
- `rows % rollout_batch_size` rows are dropped per epoch; `rows < rollout_batch_size`
  is fatal.

## 3. Launch spec template

Copy `scripts/models/<model>.sh` to `configs/slime_model.sh` and cross-check
`--num-layers`, `--hidden-size`, `--ffn-hidden-size`, `--num-attention-heads`,
`--num-query-groups`, `--vocab-size`, `--kv-channels`, `--rotary-base` against
the base `config.json`.

`configs/slime_sft.env`:

```bash
SLIME_ROOT=/path/to/slime
MEGATRON_ROOT=/path/to/Megatron-LM
TRAIN_WORK_DIR=/path/to/experiments/campaign/iter_001/checkpoints
BASE_MODEL_PATH=/path/to/base-model
MODEL_ARGS_FILE=/path/to/experiments/campaign/iter_001/configs/slime_model.sh
TORCH_DIST_ROOT=/path/to/shared/torch_dist
EXPORT_SCRIPT=/path/to/experiments/campaign/iter_001/scripts/export_slime_hf_checkpoint.py
EXPORT_HF=1
EXPORT_STEPS=all
EXPORT_EOS_TOKEN_IDS=
GPUS_PER_NODE=8
RAY_PORT=6379
RAY_DASHBOARD_PORT=8265
```

`configs/slime_sft.args` (example, 4 nodes × 8 GPUs):

```text
--actor-num-nodes 4
--actor-num-gpus-per-node 8
--prompt-data /path/to/experiments/campaign/iter_001/data/train.jsonl
--input-key messages
--loss-mask-type qwen3
--rollout-shuffle
--num-epoch 1
--rollout-batch-size 32
--global-batch-size 32
--micro-batch-size 1
--rollout-function-path slime.rollout.sft_rollout.generate_rollout
--loss-type sft_loss
--calculate-per-token-loss
--disable-compute-advantages-and-returns
--debug-train-only
--hf-checkpoint /path/to/base-model
--save /path/to/experiments/campaign/iter_001/checkpoints/megatron
--save-interval 15
--save-hf /path/to/experiments/campaign/iter_001/checkpoints/.slime-hf-export/rollout_{rollout_id}
--tensor-model-parallel-size 2
--sequence-parallel
--pipeline-model-parallel-size 1
--context-parallel-size 4
--recompute-granularity full
--recompute-method uniform
--recompute-num-layers 1
--use-dynamic-batch-size
--max-tokens-per-gpu 10240
--optimizer adam
--lr 1e-5
--lr-decay-style cosine
--min-lr 0.0
--lr-warmup-fraction 0.03
--weight-decay 0.0
--adam-beta1 0.9
--adam-beta2 0.999
--seed 42
--attention-dropout 0.0
--hidden-dropout 0.0
--accumulate-allreduce-grads-in-fp32
--attention-softmax-in-fp32
--attention-backend flash
```

## 4. HF checkpoint export & known traps

- `run_slime_sft.sh` converts HF → `torch_dist` once on node 0 (fingerprinted by
  `config.json + MODEL_ARGS`, cached under `TORCH_DIST_ROOT`, passed as
  `--ref-load` automatically; never set `--load` or `--ref-load` in `.args`).
- After training, `export_slime_hf_checkpoint.py` atomically renames
  `.slime-hf-export/rollout_<id>` → `hf-<id + 1>`, back-fills metadata, ensures
  `model.safetensors.index.json`, and writes `generation_config.json` from
  `EXPORT_EOS_TOKEN_IDS`.
- **Traps**: omitting `--save-interval` saves nothing at all; never set both
  `--num-epoch` and `--num-rollout`; `--actor-num-nodes`/`--actor-num-gpus-per-node`
  must match actual topology (Ray placement group hangs on mismatch);
  `run_slime_sft.sh` exports `SLIME_ACCELERATOR=auto` + `RAY_EXPERIMENTAL_NOSET_*=1`
  so empty `ASCEND_RT_VISIBLE_DEVICES` does not mis-select NPU.
