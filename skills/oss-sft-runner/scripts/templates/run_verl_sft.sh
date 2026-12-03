#!/bin/bash
# Launcher for one verl SFT job, invoked by launch_oss_sft.sh.
#
# Usage: bash run_verl_sft.sh <launch_env_file> <launch_args_file>
#
# <launch_env_file>  shell assignments: VERL_ROOT, VERL_ENTRYPOINT,
#                    TRAIN_WORK_DIR, BASE_MODEL_PATH, EXPORT_SCRIPT, and the
#                    optional EXPORT_* / MASTER_PORT / GPUS_PER_NODE knobs.
# <launch_args_file> one hydra override per line; '#' comments and blank lines
#                    are ignored. This file is the frozen scientific config.
#
# Rendezvous comes from the scheduler: MASTER_ADDR, NODE_COUNT, NODE_RANK.
set -u

if [ "$#" -lt 2 ]; then
    echo "Usage: run_verl_sft.sh <launch_env_file> <launch_args_file>" >&2
    exit 2
fi

ENV_FILE=$1
ARGS_FILE=$2

for path in "${ENV_FILE}" "${ARGS_FILE}"; do
    if [ ! -f "${path}" ]; then
        echo "missing launch-surface file: ${path}" >&2
        exit 2
    fi
done

# shellcheck disable=SC1090
. "${ENV_FILE}"

: "${VERL_ROOT:?set VERL_ROOT in the launch env file}"
: "${VERL_ENTRYPOINT:?set VERL_ENTRYPOINT in the launch env file}"
: "${TRAIN_WORK_DIR:?set TRAIN_WORK_DIR in the launch env file}"
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
if [[ "${GPUS_PER_NODE}" == 1 ]]; then
    MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
    NODE_COUNT=${NODE_COUNT:-1}
fi
: "${MASTER_ADDR:?scheduler did not provide MASTER_ADDR}"
: "${NODE_COUNT:?scheduler did not provide NODE_COUNT}"

MASTER_PORT=${MASTER_PORT:-6000}
NODE_RANK=${NODE_RANK:-0}
EXPORT_HF=${EXPORT_HF:-1}
EXPORT_STEPS=${EXPORT_STEPS:-latest}
EXPORT_EOS_TOKEN_IDS=${EXPORT_EOS_TOKEN_IDS:-}

export PYTHONPATH="${VERL_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# No egress on the training partition: keep every tracker local. The config
# also pins trainer.logger=["console"]; these are belt and braces.
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

ulimit -n 65536 || true

OVERRIDES=()
while IFS= read -r line || [ -n "${line}" ]; do
    line="${line%%$'\r'}"
    case "${line}" in
        ''|'#'*) continue ;;
    esac
    OVERRIDES+=("${line}")
done < "${ARGS_FILE}"

if [ "${#OVERRIDES[@]}" -eq 0 ]; then
    echo "launch args file declares no overrides: ${ARGS_FILE}" >&2
    exit 2
fi

echo "VERL_ROOT=${VERL_ROOT}"
echo "VERL_ENTRYPOINT=${VERL_ENTRYPOINT}"
echo "topology: ${NODE_COUNT} nodes x ${GPUS_PER_NODE} GPUs, node_rank=${NODE_RANK}"
printf 'override: %s\n' "${OVERRIDES[@]}"

set +e

torchrun \
    --nproc-per-node="${GPUS_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --nnodes="${NODE_COUNT}" \
    --node_rank="${NODE_RANK}" \
    --tee 3 \
    -m "${VERL_ENTRYPOINT}" \
    "${OVERRIDES[@]}"

cmd_exit_code=$?
echo "training exit status: ${cmd_exit_code}"

# Post-training HuggingFace export. Rank 0 only, and deliberately FATAL: the
# engine-owned train monitor releases evaluation on a completed job plus a
# validated hf-* checkpoint, so a job that trained but failed to export must
# surface as a failure instead of a job the monitor can never satisfy.
if [ "${cmd_exit_code}" -eq 0 ] && [ "${NODE_RANK}" = "0" ] && [ "${EXPORT_HF}" = "1" ]; then
    : "${EXPORT_SCRIPT:?set EXPORT_SCRIPT in the launch env file, or EXPORT_HF=0}"
    EXPORT_ARGS=(
        "${EXPORT_SCRIPT}"
        --work-dir "${TRAIN_WORK_DIR}"
        --verl-root "${VERL_ROOT}"
        --steps "${EXPORT_STEPS}"
    )
    if [ -n "${BASE_MODEL_PATH:-}" ]; then
        EXPORT_ARGS+=(--base-model "${BASE_MODEL_PATH}")
    fi
    for token_id in ${EXPORT_EOS_TOKEN_IDS}; do
        EXPORT_ARGS+=(--eos-token-id "${token_id}")
    done

    echo "exporting HuggingFace checkpoint(s) from ${TRAIN_WORK_DIR}"
    python "${EXPORT_ARGS[@]}"
    export_exit_code=$?
    echo "export exit status: ${export_exit_code}"
    if [ "${export_exit_code}" -ne 0 ]; then
        echo "HuggingFace export failed; failing the job so the monitor can classify it" >&2
        exit "${export_exit_code}"
    fi
fi

exit "${cmd_exit_code}"
