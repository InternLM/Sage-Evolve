#!/bin/bash
# Launcher for one miles SFT job, invoked by launch_oss_sft.sh.
#
# Usage: bash run_miles_sft.sh <launch_env_file> <launch_args_file>
#
# <launch_env_file>  shell assignments: MILES_ROOT, MEGATRON_ROOT,
#                    TRAIN_WORK_DIR, BASE_MODEL_PATH, MODEL_ARGS_FILE,
#                    TORCH_DIST_ROOT, EXPORT_SCRIPT, and the optional
#                    RECIPE_MANIFEST / EXPORT_* / RAY_* / *_TIMEOUT_SECONDS
#                    knobs.
# <launch_args_file> miles/Megatron flags, one `--flag [value]` per line; '#'
#                    comments and blank lines are ignored. This file is the
#                    frozen scientific config. Values must not contain
#                    whitespace; `--flag=value` is also accepted.
#
# Rendezvous comes from the scheduler: MASTER_ADDR, NODE_COUNT, NODE_RANK.
#
# Unlike verl, miles does not run under torchrun. It builds a Ray cluster and
# submits `train_async.py` to it, so this script owns three things the verl launcher
# does not:
#
#   1. The HuggingFace -> Megatron `torch_dist` conversion miles requires before
#      it can load a base model, cached across iterations under TORCH_DIST_ROOT.
#   2. The Ray cluster itself: the head on NODE_RANK 0, workers joining it, and
#      a gate that refuses to submit until every node is actually registered.
#   3. Exit-code propagation. `ray start` returns immediately, so a worker that
#      simply ran off the end of this script would tear its container down
#      mid-training. Workers block on a sentinel written by node 0.
#
# The Ray cluster lives and dies inside this training run. Never point this at
# an external Ray cluster so the launcher owns the full training lifecycle.
set -u

check_miles_save_paths() {
    python3 - "$1" "$2" <<'PY'
import sys
from pathlib import Path

work_dir = Path(sys.argv[1]).resolve()
args_file = Path(sys.argv[2])
args = [
    word
    for line in args_file.read_text(encoding="utf-8").splitlines()
    for word in line.partition("#")[0].split()
]
for flag, example in (
    ("--save", "megatron_ckpt"),
    ("--save-hf", ".miles-hf-export/rollout_{rollout_id}"),
):
    values = []
    for index, arg in enumerate(args):
        if arg == flag and index + 1 < len(args):
            values.append(args[index + 1])
        elif arg.startswith(flag + "="):
            values.append(arg.partition("=")[2])
    if len(values) != 1 or not Path(values[0]).is_absolute():
        raise SystemExit(f"{args_file} must declare {flag} once with an absolute path")
    save_path = Path(values[0]).resolve()
    if save_path == work_dir or not save_path.is_relative_to(work_dir):
        raise SystemExit(
            f"{flag} {values[0]} must be a strict subdirectory of TRAIN_WORK_DIR "
            f"{work_dir}; use e.g. {work_dir / example}"
        )
PY
}

if [ "${1:-}" = "--check-save-paths" ]; then
    if [ "$#" -ne 3 ]; then
        echo "Usage: run_miles_sft.sh --check-save-paths <train_work_dir> <launch_args_file>" >&2
        exit 2
    fi
    check_miles_save_paths "$2" "$3"
    exit $?
fi

if [ "$#" -lt 2 ]; then
    echo "Usage: run_miles_sft.sh <launch_env_file> <launch_args_file>" >&2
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

: "${MILES_ROOT:?set MILES_ROOT in the launch env file}"
: "${MEGATRON_ROOT:?set MEGATRON_ROOT in the launch env file}"
: "${TRAIN_WORK_DIR:?set TRAIN_WORK_DIR in the launch env file}"
: "${BASE_MODEL_PATH:?set BASE_MODEL_PATH in the launch env file}"
: "${MODEL_ARGS_FILE:?set MODEL_ARGS_FILE in the launch env file}"
: "${TORCH_DIST_ROOT:?set TORCH_DIST_ROOT in the launch env file}"
: "${MASTER_ADDR:?scheduler did not provide MASTER_ADDR}"
: "${NODE_COUNT:?scheduler did not provide NODE_COUNT}"

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
RAY_PORT=${RAY_PORT:-6379}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}
# miles saves on every epoch boundary as well as on --save-interval, so a run
# normally leaves more than one HuggingFace save behind. Exporting all of them
# keeps the monitor's newest-wins selection honest and costs nothing: the
# exporter publishes by renaming, not copying.
EXPORT_HF=${EXPORT_HF:-1}
EXPORT_STEPS=${EXPORT_STEPS:-all}
EXPORT_EOS_TOKEN_IDS=${EXPORT_EOS_TOKEN_IDS:-}
CONVERT_NUM_GPUS=${CONVERT_NUM_GPUS:-${GPUS_PER_NODE}}
CONVERT_MASTER_PORT=${CONVERT_MASTER_PORT:-6100}
CONVERT_TIMEOUT_SECONDS=${CONVERT_TIMEOUT_SECONDS:-14400}
CLUSTER_TIMEOUT_SECONDS=${CLUSTER_TIMEOUT_SECONDS:-1800}
WORKER_SETTLE_SECONDS=${WORKER_SETTLE_SECONDS:-15}
# How long a worker waits for node 0's verdict. This is an upper bound on the
# whole training run, not a poll interval.
WORKER_WAIT_SECONDS=${WORKER_WAIT_SECONDS:-604800}

# miles/utils/arguments.py imports sglang.srt.server_args.ServerArgs and
# sglang_router.launch_router.RouterArgs at module scope, purely to build its
# argparse -- so train_async.py may not start without sglang even though
# --debug-train-only never launches an inference engine. When the image carries
# everything else miles needs but not sglang, point SGLANG_OVERLAY at a
# prebuilt directory holding miles's pinned sglang/sglang-router plus the few
# small torch-independent packages the image lacks. It is placed LAST on
# PYTHONPATH and must contain no package that could shadow
# torch/transformers/flash_attn/numpy/triton/megatron, so it cannot affect
# training numerics. Leave unset when the image already provides sglang.
SGLANG_OVERLAY=${SGLANG_OVERLAY:-}
if [ -n "${SGLANG_OVERLAY}" ] && [ ! -d "${SGLANG_OVERLAY}" ]; then
    echo "FATAL: SGLANG_OVERLAY=${SGLANG_OVERLAY} is not a directory" >&2
    exit 1
fi

# miles pins both Megatron and transformer_engine, and they are version-locked:
# a Megatron at miles's pin targets the post-reorg TE module layout, and miles's
# docker/Dockerfile pins TRANSFORMER_ENGINE_VERSION after uninstalling the base
# image's TE. Megatron has no runtime TE version guard, so a too-old TE is not
# reported as a mismatch -- it dies on an unguarded
# `from transformer_engine.pytorch.quantized_tensor import QuantizedTensor` in
# megatron/core/transformer/multi_latent_attention.py, during the torch_dist
# conversion below, before training starts. On an image whose TE is older than
# miles's pin, point TE_OVERLAY at a prebuilt directory laid out as:
#   te/    transformer_engine + its prebuilt CUDA core + a transformer_engine_torch
#          extension built against THIS container's torch
#   deps/  only the python modules the image genuinely lacks
#   nccl/  the nvidia-nccl-cu12 version miles pins -- required, because the TE
#          core lib has NEEDED libnccl.so.2 and references the NCCL 2.28+/2.30
#          device API
#   .complete  manifest written only after the build verified itself
# It goes FIRST on PYTHONPATH so it shadows the image's older TE, and the build
# must have verified that it shadows nothing else. Leave unset when the image
# already provides a TE matching miles's pin.
TE_OVERLAY=${TE_OVERLAY:-}
TE_OVERLAY_PATHS=""
TE_NCCL_LIB=""
if [ -n "${TE_OVERLAY}" ]; then
    [ -d "${TE_OVERLAY}" ] || { echo "FATAL: TE_OVERLAY=${TE_OVERLAY} is not a directory" >&2; exit 1; }
    [ -f "${TE_OVERLAY}/.complete" ] || { echo "FATAL: TE_OVERLAY=${TE_OVERLAY} has no .complete marker; it was published by a failed or partial build" >&2; exit 1; }
    [ -d "${TE_OVERLAY}/te/transformer_engine" ] || { echo "FATAL: ${TE_OVERLAY}/te/transformer_engine missing" >&2; exit 1; }
    TE_OVERLAY_PATHS="${TE_OVERLAY}/te"
    [ -d "${TE_OVERLAY}/deps" ] && TE_OVERLAY_PATHS="${TE_OVERLAY_PATHS}:${TE_OVERLAY}/deps"
    TE_NCCL_LIB="${TE_OVERLAY}/nccl/nvidia/nccl/lib"
    if [ -f "${TE_NCCL_LIB}/libnccl.so.2" ]; then
        # LD_PRELOAD, not just LD_LIBRARY_PATH: `import torch` loads the NCCL
        # bundled in site-packages by ABSOLUTE path and claims the libnccl.so.2
        # SONAME before any search path is consulted, so LD_LIBRARY_PATH alone
        # leaves the image's older NCCL in charge (measured). Preloading decides
        # the SONAME before python starts, so it holds whichever of torch and TE
        # imports first -- and getting that order wrong is precisely what
        # produces `libtorch_cuda.so: undefined symbol: ncclCommWindowRegister`.
        export LD_PRELOAD="${TE_NCCL_LIB}/libnccl.so.2${LD_PRELOAD:+:${LD_PRELOAD}}"
        export LD_LIBRARY_PATH="${TE_NCCL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    else
        TE_NCCL_LIB=""
    fi
fi

export PYTHONPATH="${TE_OVERLAY_PATHS:+${TE_OVERLAY_PATHS}:}${MEGATRON_ROOT}:${MILES_ROOT}${SGLANG_OVERLAY:+:${SGLANG_OVERLAY}}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# miles selects its platform once from MILES_ACCELERATOR (miles/platforms/
# __init__.py) and accepts only "cuda" (the default when unset) or "tpu". Do NOT
# export slime's "auto" here -- miles raises ValueError on it. Leave the variable
# unset on CUDA; if the env file sets it, it is forwarded to the ray job below.
if [ -n "${MILES_ACCELERATOR:-}" ]; then
    case "${MILES_ACCELERATOR}" in
        cuda|tpu) export MILES_ACCELERATOR ;;
        *) fail "MILES_ACCELERATOR=${MILES_ACCELERATOR}; miles accepts only cuda or tpu" ;;
    esac
fi

# No egress on the training partition: keep every tracker local. The args file
# must not enable wandb either; that is asserted below.
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export no_proxy="127.0.0.1,localhost,${MASTER_ADDR},${no_proxy:-}"
export NO_PROXY="${no_proxy}"

ulimit -n 65536 || true

mkdir -p "${TRAIN_WORK_DIR}" || fail "cannot create TRAIN_WORK_DIR: ${TRAIN_WORK_DIR}"

# --------------------------------------------------------------------------
# Launch surface: the frozen model definition and the frozen scientific config
# --------------------------------------------------------------------------

[ -f "${MODEL_ARGS_FILE}" ] || fail "missing model args file: ${MODEL_ARGS_FILE}"
# miles describes a model as scripts/models/<model>.py exposing model_args() ->
# str (not slime's bash MODEL_ARGS array). Evaluate it once, here, and split it
# the way `bash -c` would, so the converter, the trainer and the cache
# fingerprint all see the same token list.
MODEL_ARGS=()
if ! MODEL_ARGS_TEXT=$(python3 - "${MODEL_ARGS_FILE}" <<'PY'
import importlib.util
import shlex
import sys
from pathlib import Path

model_file = Path(sys.argv[1]).absolute()
sys.path.insert(0, str(model_file.parent))
spec = importlib.util.spec_from_file_location("miles_model_args", model_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
fn = getattr(module, "model_args", None)
if not callable(fn):
    raise SystemExit(f"{sys.argv[1]} defines no callable model_args()")
text = fn()
if not isinstance(text, str):
    raise SystemExit(f"model_args() must return str, got {type(text).__name__}")
for token in shlex.split(text):
    print(token)
PY
); then
    fail "${MODEL_ARGS_FILE} must define model_args() returning the Megatron model flags as a string (see miles' scripts/models/*.py)"
fi
while IFS= read -r token; do
    [ -n "${token}" ] && MODEL_ARGS+=("${token}")
done <<<"${MODEL_ARGS_TEXT}"
[ "${#MODEL_ARGS[@]}" -gt 0 ] || fail "model_args() is empty: ${MODEL_ARGS_FILE}"

TRAIN_ARGS=()
# Word-split each line, but keep pathname expansion off: a value such as
# rollout_{rollout_id} or a path with a wildcard must reach miles verbatim.
set -f
while IFS= read -r line || [ -n "${line}" ]; do
    line="${line%%$'\r'}"
    line="${line%%#*}"
    # shellcheck disable=SC2206
    tokens=(${line})
    [ "${#tokens[@]}" -eq 0 ] && continue
    TRAIN_ARGS+=("${tokens[@]}")
done < "${ARGS_FILE}"
set +f

[ "${#TRAIN_ARGS[@]}" -gt 0 ] || fail "launch args file declares no arguments: ${ARGS_FILE}"

# argparse keeps the LAST occurrence of a repeated flag, so a duplicate would
# make every assertion below check a value miles does not use.
seen_flags=""
for token in "${TRAIN_ARGS[@]}"; do
    case "${token}" in
        --*) ;;
        *) continue ;;
    esac
    flag="${token%%=*}"
    case " ${seen_flags} " in
        *" ${flag} "*) fail "duplicate flag in ${ARGS_FILE}: ${flag}" ;;
    esac
    seen_flags="${seen_flags} ${flag}"
done

has_arg() {
    local wanted=$1 token
    for token in "${TRAIN_ARGS[@]}"; do
        [ "${token}" = "${wanted}" ] && return 0
        case "${token}" in "${wanted}="*) return 0 ;; esac
    done
    return 1
}

arg_value() {
    local wanted=$1 index
    for ((index = 0; index < ${#TRAIN_ARGS[@]}; index++)); do
        case "${TRAIN_ARGS[index]}" in
            "${wanted}")
                [ $((index + 1)) -lt "${#TRAIN_ARGS[@]}" ] || return 1
                printf '%s' "${TRAIN_ARGS[$((index + 1))]}"
                return 0
                ;;
            "${wanted}="*)
                printf '%s' "${TRAIN_ARGS[index]#*=}"
                return 0
                ;;
        esac
    done
    return 1
}

require_value() {
    local wanted=$1 value
    value=$(arg_value "${wanted}") || fail "${ARGS_FILE} must set ${wanted}"
    [ -n "${value}" ] || fail "${ARGS_FILE} sets ${wanted} with an empty value"
    printf '%s' "${value}"
}

for required in --prompt-data --input-key --hf-checkpoint --save --save-interval \
                --save-hf --loss-type --rollout-function-path --rollout-batch-size \
                --loss-mask-type --actor-num-nodes --actor-num-gpus-per-node; do
    require_value "${required}" >/dev/null
done

# --debug-train-only keeps miles from standing up SGLang rollout engines. SFT
# generates nothing; without it the job allocates inference GPUs it never uses
# and the placement group never fits.
has_arg --disable-compute-advantages-and-returns || \
    fail "${ARGS_FILE} must set --disable-compute-advantages-and-returns for SFT (miles' own scripts/run_qwen3_sft.py sets it with --loss-type sft_loss)"
has_arg --debug-train-only || fail "${ARGS_FILE} must set --debug-train-only for SFT"

for forbidden in --apply-chat-template --load --ref-load --use-wandb --wandb-key; do
    has_arg "${forbidden}" || continue
    case "${forbidden}" in
        --apply-chat-template)
            fail "${ARGS_FILE} sets --apply-chat-template: the SFT rollout needs the raw message list to build a loss mask from, and a pre-rendered string would be tokenized with no supervision boundary" ;;
        --load)
            fail "${ARGS_FILE} sets --load: each iteration trains from the frozen base model, and --load would silently resume from whatever actor checkpoint it points at" ;;
        --ref-load)
            fail "${ARGS_FILE} sets --ref-load: this launcher derives it from TORCH_DIST_ROOT so the converted base model and the cache key cannot drift apart" ;;
        *)
            fail "${ARGS_FILE} sets ${forbidden}: the training partition has no egress; keep trackers local" ;;
    esac
done

# Setting both is not an error in miles: it logs "num_epoch will be ignored" and
# trains for --num-rollout steps. That is a silent recipe change.
if has_arg --num-epoch && has_arg --num-rollout; then
    fail "${ARGS_FILE} sets both --num-epoch and --num-rollout; miles ignores --num-epoch and trains --num-rollout steps"
fi
if ! has_arg --num-epoch && ! has_arg --num-rollout; then
    fail "${ARGS_FILE} must set exactly one of --num-epoch or --num-rollout"
fi

LOSS_TYPE=$(require_value --loss-type) || exit 2
[ "${LOSS_TYPE}" = "sft_loss" ] || fail "--loss-type must be sft_loss for an SFT run, got ${LOSS_TYPE}"

ROLLOUT_FN=$(require_value --rollout-function-path) || exit 2
[ "${ROLLOUT_FN}" = "miles.rollout.sft_rollout.generate_rollout" ] || \
    fail "--rollout-function-path must be miles.rollout.sft_rollout.generate_rollout, got ${ROLLOUT_FN}"

ACTOR_NODES=$(require_value --actor-num-nodes) || exit 2
ACTOR_GPUS=$(require_value --actor-num-gpus-per-node) || exit 2
[ "${ACTOR_NODES}" = "${NODE_COUNT}" ] || \
    fail "--actor-num-nodes ${ACTOR_NODES} does not match the scheduler's NODE_COUNT ${NODE_COUNT}: miles would wait forever for a placement group that cannot fit, or leave nodes idle. Re-freeze the launch spec for this topology."
[ "${ACTOR_GPUS}" = "${GPUS_PER_NODE}" ] || \
    fail "--actor-num-gpus-per-node ${ACTOR_GPUS} does not match GPUS_PER_NODE ${GPUS_PER_NODE}"

HF_CHECKPOINT=$(require_value --hf-checkpoint) || exit 2
[ "${HF_CHECKPOINT}" = "${BASE_MODEL_PATH}" ] || \
    fail "--hf-checkpoint ${HF_CHECKPOINT} differs from BASE_MODEL_PATH ${BASE_MODEL_PATH}. The torch_dist cache is keyed on BASE_MODEL_PATH, so the run would initialize from one model and export against another."
[ -f "${BASE_MODEL_PATH}/config.json" ] || fail "no config.json under BASE_MODEL_PATH: ${BASE_MODEL_PATH}"

PROMPT_DATA=$(require_value --prompt-data) || exit 2
[ -f "${PROMPT_DATA}" ] || fail "--prompt-data does not exist: ${PROMPT_DATA}"
INPUT_KEY=$(require_value --input-key) || exit 2
ROLLOUT_BATCH_SIZE=$(require_value --rollout-batch-size) || exit 2
# miles defaults --loss-mask-type to "qwen". The converter had to know the
# family to decide what was representable, so leaving it implicit here is how a
# recipe converted for one tokenizer ends up masked for another.
LOSS_MASK_TYPE=$(require_value --loss-mask-type) || exit 2
case "${LOSS_MASK_TYPE}" in
    qwen|qwen3|distill_qwen) ;;
    *) fail "--loss-mask-type ${LOSS_MASK_TYPE} is not offered by miles (choices: qwen, qwen3, distill_qwen; qwen3_5 is slime-only)" ;;
esac

SAVE_HF=$(require_value --save-hf) || exit 2
check_miles_save_paths "${TRAIN_WORK_DIR}" "${ARGS_FILE}" || exit 2
case "${SAVE_HF}" in
    *'{rollout_id}'*) ;;
    *) fail "--save-hf ${SAVE_HF} has no {rollout_id} placeholder: miles would overwrite the same directory on every save and the export could not tell the checkpoints apart" ;;
esac
[ "$(basename "${SAVE_HF}")" = 'rollout_{rollout_id}' ] || \
    fail "--save-hf must end in rollout_{rollout_id}; the export script identifies saves by that name, got $(basename "${SAVE_HF}")"

SAVE_HF_ROOT=$(dirname "${SAVE_HF}")
case "$(basename "${SAVE_HF_ROOT}")" in
    hf-*) fail "the --save-hf staging directory ${SAVE_HF_ROOT} matches the monitor's hf-* glob; the monitor would pick up a checkpoint while the trainer is still writing shards into it" ;;
esac

# --------------------------------------------------------------------------
# Cheap preflight on the recipe itself
#
# miles asserts num_rollout > 0 only after the entire Ray cluster is up, and its
# JSONL reader drops malformed lines with a printed warning instead of failing.
# Both are much cheaper to catch here than 64 GPUs later.
#
# RECIPE_MANIFEST, when set, is the conversion manifest written by
# scripts/jsonl_to_miles_jsonl.py. Checking the launch spec against it is what
# makes "the data this job trains on" and "the data the recipe was converted
# into" the same claim rather than two independent ones.
# --------------------------------------------------------------------------

python3 - "${PROMPT_DATA}" "${INPUT_KEY}" "${ROLLOUT_BATCH_SIZE}" \
          "${LOSS_MASK_TYPE}" "${RECIPE_MANIFEST:-}" <<'PY' || fail "prompt data preflight failed"
import json
import sys

path, input_key, rollout_batch_size, loss_mask_type, manifest_path = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    sys.argv[4],
    sys.argv[5],
)
rows = 0
bad = []
with open(path, "r", encoding="utf-8") as handle:
    for number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            bad.append(f"line {number}: {error}")
            continue
        if input_key not in record:
            bad.append(f"line {number}: no {input_key!r} key")
        rows += 1
        if len(bad) >= 5:
            break

if bad:
    print("prompt data does not match --input-key: " + "; ".join(bad), file=sys.stderr)
    print(
        "miles's reader skips malformed lines and keeps going, so this would "
        "shrink the dataset silently rather than fail the job.",
        file=sys.stderr,
    )
    raise SystemExit(1)

per_epoch = rows // rollout_batch_size
if per_epoch == 0:
    print(
        f"{rows} rows is fewer than --rollout-batch-size {rollout_batch_size}: "
        "num_rollout_per_epoch would be 0 and miles asserts on it after the "
        "whole cluster is up.",
        file=sys.stderr,
    )
    raise SystemExit(1)
dropped = rows - per_epoch * rollout_batch_size
print(f"prompt data: {rows} rows, {per_epoch} rollouts/epoch, {dropped} rows dropped per epoch")

if manifest_path:
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    output = manifest.get("output", {})
    settings = manifest.get("settings", {})
    drift = []
    if output.get("path") != path:
        drift.append(f"--prompt-data {path} != manifest output {output.get('path')}")
    if output.get("messages_key") != input_key:
        drift.append(
            f"--input-key {input_key} != manifest messages_key {output.get('messages_key')}"
        )
    if settings.get("loss_mask_type") != loss_mask_type:
        drift.append(
            f"--loss-mask-type {loss_mask_type} != manifest loss_mask_type "
            f"{settings.get('loss_mask_type')}"
        )
    if output.get("rows") != rows:
        drift.append(f"{rows} rows on disk != manifest rows {output.get('rows')}")
    if drift:
        print(
            "launch spec disagrees with the conversion manifest "
            f"{manifest_path}: " + "; ".join(drift),
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"recipe manifest cross-check passed: {manifest_path}")
PY

echo "MILES_ROOT=${MILES_ROOT}"
echo "MEGATRON_ROOT=${MEGATRON_ROOT}"
echo "topology: ${NODE_COUNT} nodes x ${GPUS_PER_NODE} GPUs, node_rank=${NODE_RANK}"
printf 'model arg: %s\n' "${MODEL_ARGS[@]}"
printf 'train arg: %s\n' "${TRAIN_ARGS[@]}"

# --------------------------------------------------------------------------
# HuggingFace -> Megatron torch_dist, cached across iterations
#
# miles cannot load an HF checkpoint directly; --ref-load wants a Megatron
# torch_dist checkpoint. Converting it once per campaign instead of once per
# iteration means TORCH_DIST_ROOT is mutable shared state, so every entry
# carries a provenance record and a mismatch on reuse is fatal rather than a
# silent "trained from a different base model".
# --------------------------------------------------------------------------

TORCH_DIST_NAME=${TORCH_DIST_NAME:-$(basename "${BASE_MODEL_PATH}")}
TORCH_DIST_PATH="${TORCH_DIST_ROOT}/${TORCH_DIST_NAME}"
TORCH_DIST_PROVENANCE="${TORCH_DIST_PATH}/miles_torch_dist.json"
TORCH_DIST_LOCK="${TORCH_DIST_ROOT}/.lock-${TORCH_DIST_NAME}"

fingerprint() {
    python3 - "${BASE_MODEL_PATH}" "${MODEL_ARGS[@]}" <<'PY'
import hashlib
import sys

base, model_args = sys.argv[1], sys.argv[2:]
digest = hashlib.sha256()
with open(f"{base}/config.json", "rb") as handle:
    digest.update(handle.read())
digest.update(b"\x00model_args\x00")
digest.update("\x00".join(model_args).encode("utf-8"))
print(digest.hexdigest())
PY
}

torch_dist_ready() {
    [ -f "${TORCH_DIST_PATH}/latest_checkpointed_iteration.txt" ] && \
        [ -f "${TORCH_DIST_PROVENANCE}" ]
}

check_provenance() {
    local expected=$1 recorded
    recorded=$(python3 -c \
        'import json,sys; print(json.load(open(sys.argv[1])).get("fingerprint", ""))' \
        "${TORCH_DIST_PROVENANCE}") || return 1
    [ "${recorded}" = "${expected}" ] && return 0
    cat >&2 <<EOF
torch_dist cache mismatch at ${TORCH_DIST_PATH}
  recorded fingerprint: ${recorded}
  this job's fingerprint: ${expected}
The cached conversion was produced from a different base model config or a
different MODEL_ARGS file. Training against it would silently change the model
this campaign is evolving. Point TORCH_DIST_NAME at a new entry, or delete the
stale one after confirming no running job is using it.
EOF
    return 1
}

FINGERPRINT=$(fingerprint) || fail "could not fingerprint the base model config"
echo "torch_dist cache: ${TORCH_DIST_PATH} (fingerprint ${FINGERPRINT:0:12})"

convert_torch_dist() {
    local staging="${TORCH_DIST_ROOT}/.staging-${TORCH_DIST_NAME}.$$"
    rm -rf "${staging}"
    mkdir -p "${staging}" || return 1

    echo "converting ${BASE_MODEL_PATH} to torch_dist on ${CONVERT_NUM_GPUS} GPUs"
    torchrun \
        --nproc-per-node="${CONVERT_NUM_GPUS}" \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr=127.0.0.1 \
        --master_port="${CONVERT_MASTER_PORT}" \
        "${MILES_ROOT}/tools/convert_hf_to_torch_dist.py" \
        "${MODEL_ARGS[@]}" \
        --hf-checkpoint "${BASE_MODEL_PATH}" \
        --save "${staging}"
    local status=$?
    if [ "${status}" -ne 0 ]; then
        rm -rf "${staging}"
        return "${status}"
    fi
    if [ ! -f "${staging}/latest_checkpointed_iteration.txt" ]; then
        rm -rf "${staging}"
        echo "conversion wrote no latest_checkpointed_iteration.txt under ${staging}" >&2
        return 1
    fi

    python3 - "${staging}/miles_torch_dist.json" "${FINGERPRINT}" \
             "${BASE_MODEL_PATH}" "${MODEL_ARGS_FILE}" "${MILES_ROOT}" <<'PY' || return 1
import datetime
import json
import sys

path, fingerprint, base, model_args_file, miles_root = sys.argv[1:6]
with open(path, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "artifact_type": "miles_torch_dist_provenance",
            "schema_version": "1.0",
            "fingerprint": fingerprint,
            "base_model": base,
            "model_args_file": model_args_file,
            "miles_root": miles_root,
            "converted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        handle,
        indent=2,
        sort_keys=True,
    )
    handle.write("\n")
PY

    # Publish atomically: a reader either sees no entry or a complete one.
    mv "${staging}" "${TORCH_DIST_PATH}" || {
        rm -rf "${staging}"
        return 1
    }
    return 0
}

wait_for_torch_dist() {
    local deadline=$((SECONDS + CONVERT_TIMEOUT_SECONDS))
    while [ "${SECONDS}" -lt "${deadline}" ]; do
        if torch_dist_ready; then
            return 0
        fi
        sleep 20
    done
    return 1
}

if [ "${NODE_RANK}" = "0" ]; then
    mkdir -p "${TORCH_DIST_ROOT}" || fail "cannot create TORCH_DIST_ROOT: ${TORCH_DIST_ROOT}"
    if torch_dist_ready; then
        echo "reusing cached torch_dist checkpoint"
        check_provenance "${FINGERPRINT}" || exit 2
    elif mkdir "${TORCH_DIST_LOCK}" 2>/dev/null; then
        # This job owns the conversion. The lock is a directory so the claim is
        # atomic on the shared filesystem.
        trap 'rmdir "${TORCH_DIST_LOCK}" 2>/dev/null || true' EXIT
        convert_torch_dist || fail "torch_dist conversion failed; nothing was published to ${TORCH_DIST_PATH}"
        rmdir "${TORCH_DIST_LOCK}" 2>/dev/null || true
        trap - EXIT
        echo "torch_dist conversion published to ${TORCH_DIST_PATH}"
    else
        # Another iteration's job is converting the same entry right now.
        echo "another job holds ${TORCH_DIST_LOCK}; waiting for it to publish"
        wait_for_torch_dist || fail "timed out after ${CONVERT_TIMEOUT_SECONDS}s waiting for ${TORCH_DIST_PATH}. If no job is converting, remove the stale lock ${TORCH_DIST_LOCK}."
        check_provenance "${FINGERPRINT}" || exit 2
    fi
fi

TRAIN_ARGS+=(--ref-load "${TORCH_DIST_PATH}")

# --------------------------------------------------------------------------
# Ray cluster bootstrap
#
# --gang-start means every replica starts together, so node 0 clears the
# sentinel directory before any worker can reasonably have read it, and workers
# wait WORKER_SETTLE_SECONDS before their first look. A sentinel that survives
# anyway points at a dead head, which the join retry below catches.
# --------------------------------------------------------------------------

LAUNCH_DIR="${TRAIN_WORK_DIR}/.miles-launch"
HEAD_READY="${LAUNCH_DIR}/head_ready"
NODE0_DONE="${LAUNCH_DIR}/node0.done"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "${NVLINK_COUNT}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK=${HAS_NVLINK} (detected ${NVLINK_COUNT} NVLink references)"

stop_ray() {
    ray stop --force >/dev/null 2>&1 || true
}

wait_for_file() {
    local path=$1 deadline=$((SECONDS + $2))
    while [ "${SECONDS}" -lt "${deadline}" ]; do
        [ -f "${path}" ] && return 0
        sleep 5
    done
    return 1
}

if [ "${NODE_RANK}" = "0" ]; then
    rm -rf "${LAUNCH_DIR}"
    mkdir -p "${LAUNCH_DIR}" || fail "cannot create ${LAUNCH_DIR}"

    stop_ray
    ray start --head \
        --node-ip-address "${MASTER_ADDR}" \
        --port "${RAY_PORT}" \
        --num-gpus "${GPUS_PER_NODE}" \
        --disable-usage-stats \
        --dashboard-host=0.0.0.0 \
        --dashboard-port="${RAY_DASHBOARD_PORT}" || fail "ray head failed to start"

    printf '%s:%s\n' "${MASTER_ADDR}" "${RAY_PORT}" > "${HEAD_READY}"
    echo "ray head up at ${MASTER_ADDR}:${RAY_PORT}; waiting for ${NODE_COUNT} nodes"

    # train_async.py's placement group waits for GPUs rather than failing, so a worker
    # that never joined turns into a job that hangs instead of one that fails.
    # Gate the submission on the registered node count instead.
    cluster_deadline=$((SECONDS + CLUSTER_TIMEOUT_SECONDS))
    while :; do
        alive=$(python3 -c 'import ray, sys
ray.init(address="auto", log_to_driver=False)
print(sum(1 for node in ray.nodes() if node.get("Alive")))' 2>/dev/null) || alive=0
        [ -z "${alive}" ] && alive=0
        if [ "${alive}" -ge "${NODE_COUNT}" ]; then
            echo "ray cluster complete: ${alive}/${NODE_COUNT} nodes"
            break
        fi
        if [ "${SECONDS}" -ge "${cluster_deadline}" ]; then
            stop_ray
            fail "only ${alive}/${NODE_COUNT} ray nodes registered within ${CLUSTER_TIMEOUT_SECONDS}s"
        fi
        echo "waiting for ray nodes: ${alive}/${NODE_COUNT}"
        sleep 10
    done
else
    sleep "${WORKER_SETTLE_SECONDS}"
    wait_for_file "${HEAD_READY}" "${CLUSTER_TIMEOUT_SECONDS}" || \
        fail "node ${NODE_RANK}: head never announced itself at ${HEAD_READY}"

    stop_ray
    joined=0
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        if ray start --address="${MASTER_ADDR}:${RAY_PORT}" \
                     --num-gpus "${GPUS_PER_NODE}" \
                     --disable-usage-stats; then
            joined=1
            break
        fi
        echo "node ${NODE_RANK}: ray join attempt ${attempt} failed; retrying"
        sleep 15
    done
    [ "${joined}" = "1" ] || fail "node ${NODE_RANK}: could not join the ray cluster at ${MASTER_ADDR}:${RAY_PORT}"
    echo "node ${NODE_RANK}: joined the ray cluster"

    # ray start returns immediately. Block until node 0 reports the outcome,
    # then exit with the same status so the scheduler sees one verdict.
    if ! wait_for_file "${NODE0_DONE}" "${WORKER_WAIT_SECONDS}"; then
        stop_ray
        fail "node ${NODE_RANK}: node 0 never reported an outcome"
    fi
    worker_exit_code=$(cat "${NODE0_DONE}" 2>/dev/null || echo 1)
    echo "node ${NODE_RANK}: node 0 reported exit status ${worker_exit_code}"
    stop_ray
    exit "${worker_exit_code}"
fi

# --------------------------------------------------------------------------
# Training (node 0 only from here on)
# --------------------------------------------------------------------------

RUNTIME_ENV_JSON=$(python3 - "${MEGATRON_ROOT}" "${MILES_ROOT}" "${HAS_NVLINK}" \
                              "${PYTORCH_CUDA_ALLOC_CONF}" "${SGLANG_OVERLAY}" \
                              "${TE_OVERLAY_PATHS}" "${LD_PRELOAD:-}" "${LD_LIBRARY_PATH:-}" <<'PY'
import json
import os
import sys

(megatron, miles_root, has_nvlink, alloc_conf, sglang_overlay,
 te_overlay_paths, ld_preload, ld_library_path) = sys.argv[1:9]
# This REPLACES PYTHONPATH for every ray worker rather than extending it, so any
# overlay has to be named here as well -- one reached only via the driver's
# exported PYTHONPATH would be invisible inside the ray job. The TE overlay goes
# FIRST, so it shadows the image's older transformer_engine; the sglang overlay
# goes last, after megatron and miles.
parts = te_overlay_paths.split(":") + [megatron, miles_root, sglang_overlay]
python_path = ":".join(p for p in parts if p)
env_vars = {
    "PYTHONPATH": python_path,
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "NCCL_NVLS_ENABLE": has_nvlink,
    "PYTORCH_CUDA_ALLOC_CONF": alloc_conf,
    "PYTHONUNBUFFERED": "1",
    "WANDB_MODE": "offline",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
if os.environ.get("MILES_ACCELERATOR"):
    env_vars["MILES_ACCELERATOR"] = os.environ["MILES_ACCELERATOR"]
# The loader variables are passed through ALREADY COMPOSED by the driver rather
# than rebuilt from the overlay path, because this dict may replace the worker's
# value outright: rebuilding would silently drop the CUDA driver library
# directory and leave the workers unable to find libcuda.so.1. Passing the
# driver's full value is correct whether ray replaces or prepends.
if ld_preload:
    env_vars["LD_PRELOAD"] = ld_preload
if ld_library_path:
    env_vars["LD_LIBRARY_PATH"] = ld_library_path
print(json.dumps({"env_vars": env_vars}))
PY
) || fail "could not build the ray runtime environment"

set +e

ray job submit \
    --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 "${MILES_ROOT}/train_async.py" \
    "${MODEL_ARGS[@]}" \
    "${TRAIN_ARGS[@]}"

cmd_exit_code=$?
echo "training exit status: ${cmd_exit_code}"

# Post-training HuggingFace export. Rank 0 only, and deliberately FATAL: the
# engine-owned train monitor releases evaluation on a completed job plus a
# validated hf-* checkpoint, so a job that trained but failed to export must
# surface as a failure instead of a job the monitor can never satisfy.
if [ "${cmd_exit_code}" -eq 0 ] && [ "${EXPORT_HF}" = "1" ]; then
    : "${EXPORT_SCRIPT:?set EXPORT_SCRIPT in the launch env file, or EXPORT_HF=0}"
    EXPORT_ARGS=(
        "${EXPORT_SCRIPT}"
        --work-dir "${TRAIN_WORK_DIR}"
        --staging-root "${SAVE_HF_ROOT}"
        --base-model "${BASE_MODEL_PATH}"
        --steps "${EXPORT_STEPS}"
        --framework miles
    )
    for token_id in ${EXPORT_EOS_TOKEN_IDS}; do
        EXPORT_ARGS+=(--eos-token-id "${token_id}")
    done

    echo "exporting HuggingFace checkpoint(s) from ${SAVE_HF_ROOT}"
    python3 "${EXPORT_ARGS[@]}"
    export_exit_code=$?
    # miles' hf_export publishes safetensors via the snapshot publisher, which can leave 0600 files
    # as root inside the container; ensure non-root login/eval processes can read them.
    chmod -R a+rX "${TRAIN_WORK_DIR}" 2>/dev/null || true
    echo "export exit status: ${export_exit_code}"
    if [ "${export_exit_code}" -ne 0 ]; then
        echo "HuggingFace export failed; failing the job so the monitor can classify it" >&2
        cmd_exit_code="${export_exit_code}"
    fi
fi

# Release the workers before tearing the cluster down, so they exit on their own
# with the same verdict instead of dying when the head disappears.
printf '%s\n' "${cmd_exit_code}" > "${NODE0_DONE}"
sleep 5
stop_ray

exit "${cmd_exit_code}"
