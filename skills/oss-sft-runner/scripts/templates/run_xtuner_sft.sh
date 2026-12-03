#!/bin/bash
# Distributed launcher for one XTuner SFT run. Invoked by launch_oss_sft.sh
# (or directly for standalone single-node / multi-node runs).
#
# Usage: bash run_xtuner_sft.sh <launch_env_file> <launch_args_file>
#
# <launch_env_file>  shell assignments: XTUNER_ROOT, XTUNER_ENTRYPOINT,
#                    XTUNER_CONFIG_FILE, TRAIN_WORK_DIR, BASE_MODEL_PATH,
#                    EXPORT_SCRIPT, and optional XTUNER_CONFIG_FLAG /
#                    XTUNER_META_FILE / EXPORT_* / MASTER_PORT / GPUS_PER_NODE.
# <launch_args_file> optional extra CLI arguments passed after the config file
#                    (one flag or flag+value per line; '#' comments and blank
#                    lines are ignored). May contain only comments when all
#                    scientific settings live in XTUNER_CONFIG_FILE.
#
# Distributed topology defaults to single-node (MASTER_ADDR=127.0.0.1,
# NODE_COUNT=1, NODE_RANK=0); override via environment for multi-node runs.
set -u

if [ "$#" -lt 2 ]; then
    echo "Usage: run_xtuner_sft.sh <launch_env_file> <launch_args_file>" >&2
    exit 2
fi

ENV_FILE=$1
ARGS_FILE=$2

fail() {
    echo "$*" >&2
    exit 2
}

for path in "${ENV_FILE}" "${ARGS_FILE}"; do
    [ -f "${path}" ] || fail "missing launch-surface file: ${path}"
done

# shellcheck disable=SC1090
. "${ENV_FILE}"

: "${XTUNER_ROOT:?set XTUNER_ROOT in the launch env file}"
: "${XTUNER_ENTRYPOINT:?set XTUNER_ENTRYPOINT in the launch env file (module name or .py script)}"
: "${XTUNER_CONFIG_FILE:?set XTUNER_CONFIG_FILE in the launch env file}"
: "${TRAIN_WORK_DIR:?set TRAIN_WORK_DIR in the launch env file}"

[ -d "${XTUNER_ROOT}" ] || fail "XTUNER_ROOT is not a directory: ${XTUNER_ROOT}"
[ -f "${XTUNER_CONFIG_FILE}" ] || fail "missing XTUNER_CONFIG_FILE: ${XTUNER_CONFIG_FILE}"

XTUNER_CONFIG_FLAG=${XTUNER_CONFIG_FLAG:-}
XTUNER_META_FILE=${XTUNER_META_FILE:-}
if [ -n "${XTUNER_META_FILE}" ] && [ ! -f "${XTUNER_META_FILE}" ]; then
    fail "missing XTUNER_META_FILE: ${XTUNER_META_FILE}"
fi

MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
NODE_COUNT=${NODE_COUNT:-1}
NODE_RANK=${NODE_RANK:-0}
if [ -z "${GPUS_PER_NODE:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]; then
        GPUS_PER_NODE=$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")
    elif command -v nvidia-smi >/dev/null 2>&1; then
        GPUS_PER_NODE=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
    fi
fi
: "${GPUS_PER_NODE:?set GPUS_PER_NODE in the launch env file or environment}"

EXPORT_HF=${EXPORT_HF:-1}
EXPORT_STEPS=${EXPORT_STEPS:-all}
EXPORT_EOS_TOKEN_IDS=${EXPORT_EOS_TOKEN_IDS:-}
EXPORT_PAD_TOKEN_ID=${EXPORT_PAD_TOKEN_ID:-}

export PYTHONPATH="${XTUNER_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

ulimit -n 65536 || true
mkdir -p "${TRAIN_WORK_DIR}" || fail "cannot create TRAIN_WORK_DIR: ${TRAIN_WORK_DIR}"

python3 -m py_compile "${XTUNER_CONFIG_FILE}" || fail "invalid Python syntax in ${XTUNER_CONFIG_FILE}"
if [ -n "${XTUNER_META_FILE}" ]; then
    python3 -m json.tool "${XTUNER_META_FILE}" >/dev/null || fail "invalid JSON in ${XTUNER_META_FILE}"
fi

EXTRA_ARGS=()
set -f
while IFS= read -r line || [ -n "${line}" ]; do
    line="${line%%$'\r'}"
    line="${line%%#*}"
    # shellcheck disable=SC2206
    tokens=(${line})
    [ "${#tokens[@]}" -eq 0 ] && continue
    EXTRA_ARGS+=("${tokens[@]}")
done < "${ARGS_FILE}"
set +f

ENTRY_CMD=()
if [ -f "${XTUNER_ENTRYPOINT}" ]; then
    ENTRY_CMD+=("${XTUNER_ENTRYPOINT}")
else
    ENTRY_CMD+=(-m "${XTUNER_ENTRYPOINT}")
fi

CONFIG_CMD=()
if [ -n "${XTUNER_CONFIG_FLAG}" ]; then
    CONFIG_CMD+=("${XTUNER_CONFIG_FLAG}" "${XTUNER_CONFIG_FILE}")
else
    CONFIG_CMD+=("${XTUNER_CONFIG_FILE}")
fi

echo "XTUNER_ROOT=${XTUNER_ROOT}"
echo "XTUNER_ENTRYPOINT=${XTUNER_ENTRYPOINT}"
echo "XTUNER_CONFIG_FILE=${XTUNER_CONFIG_FILE}"
[ -n "${XTUNER_META_FILE}" ] && echo "XTUNER_META_FILE=${XTUNER_META_FILE}"
echo "TRAIN_WORK_DIR=${TRAIN_WORK_DIR}"
echo "topology: ${NODE_COUNT} nodes x ${GPUS_PER_NODE} GPUs, node_rank=${NODE_RANK}, master=${MASTER_ADDR}:${MASTER_PORT}"
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    printf 'extra arg: %s\n' "${EXTRA_ARGS[@]}"
fi

set +e

torchrun \
    --nproc-per-node="${GPUS_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --nnodes="${NODE_COUNT}" \
    --node_rank="${NODE_RANK}" \
    --tee 3 \
    "${ENTRY_CMD[@]}" \
    "${CONFIG_CMD[@]}" \
    "${EXTRA_ARGS[@]}"

cmd_exit_code=$?
echo "training exit status: ${cmd_exit_code}"

if [ "${cmd_exit_code}" -eq 0 ] && [ "${NODE_RANK}" = "0" ] && [ "${EXPORT_HF}" = "1" ]; then
    : "${EXPORT_SCRIPT:?set EXPORT_SCRIPT in the launch env file, or EXPORT_HF=0}"
    EXPORT_ARGS=(
        "${EXPORT_SCRIPT}"
        --work-dir "${TRAIN_WORK_DIR}"
        --steps "${EXPORT_STEPS}"
    )
    if [ -n "${BASE_MODEL_PATH:-}" ]; then
        EXPORT_ARGS+=(--base-model "${BASE_MODEL_PATH}")
    fi
    for token_id in ${EXPORT_EOS_TOKEN_IDS}; do
        EXPORT_ARGS+=(--eos-token-id "${token_id}")
    done
    if [ -n "${EXPORT_PAD_TOKEN_ID}" ]; then
        EXPORT_ARGS+=(--pad-token-id "${EXPORT_PAD_TOKEN_ID}")
    fi

    echo "validating and finalizing XTuner HuggingFace checkpoint(s) under ${TRAIN_WORK_DIR}"
    python3 "${EXPORT_ARGS[@]}"
    export_exit_code=$?
    chmod -R a+rX "${TRAIN_WORK_DIR}" 2>/dev/null || true
    echo "export exit status: ${export_exit_code}"
    if [ "${export_exit_code}" -ne 0 ]; then
        echo "HuggingFace export validation failed; failing the run so the monitor can classify it" >&2
        exit "${export_exit_code}"
    fi
fi

exit "${cmd_exit_code}"
