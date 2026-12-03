#!/bin/bash
# Launcher for one AReaL SFT job (SPMD mode under torchrun).
# Invoked by launch_oss_sft.sh.
#
# Usage: bash run_areal_sft.sh <launch_env_file> <launch_args_file>
#
# <launch_env_file>  shell assignments: AREAL_ROOT, AREAL_ENTRYPOINT,
#                    TRAIN_WORK_DIR, BASE_MODEL_PATH, EXPORT_SCRIPT, and the
#                    optional AREAL_CONFIG_FILE / RECIPE_MANIFEST / EXPORT_* /
#                    MASTER_PORT / GPUS_PER_NODE knobs.
# <launch_args_file> one OmegaConf/Hydra override (key=value) per line; '#'
#                    comments and blank lines are ignored. This file is the
#                    frozen scientific config.
#
# Rendezvous comes from the scheduler: MASTER_ADDR, NODE_COUNT, NODE_RANK.
#
# AReaL supports both a single-controller mode (Ray/Slurm/LocalScheduler) and
# SPMD mode (AREAL_SPMD_MODE=1 under torchrun). This launcher forces SPMD mode
# so every training process lives directly inside this training run and the
# engine's LightweightTrainMonitor tracks it via train.exit_code.
set -u

if [ "$#" -lt 2 ]; then
    echo "Usage: run_areal_sft.sh <launch_env_file> <launch_args_file>" >&2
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

: "${AREAL_ROOT:?set AREAL_ROOT in the launch env file}"
: "${AREAL_ENTRYPOINT:?set AREAL_ENTRYPOINT in the launch env file}"
: "${TRAIN_WORK_DIR:?set TRAIN_WORK_DIR in the launch env file}"
if [ "${NODE_COUNT:-}" = 1 ] && [ "${GPUS_PER_NODE:-}" = 1 ]; then
    MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
fi
: "${MASTER_ADDR:?scheduler did not provide MASTER_ADDR}"
: "${NODE_COUNT:?scheduler did not provide NODE_COUNT}"

[ -d "${AREAL_ROOT}/areal" ] || fail "AREAL_ROOT does not look like an AReaL checkout: ${AREAL_ROOT}"
[ -f "${AREAL_ENTRYPOINT}" ] || fail "missing AREAL_ENTRYPOINT script: ${AREAL_ENTRYPOINT}"

AREAL_CONFIG_FILE=${AREAL_CONFIG_FILE:-}
if [ -n "${AREAL_CONFIG_FILE}" ] && [ ! -f "${AREAL_CONFIG_FILE}" ]; then
    fail "missing AREAL_CONFIG_FILE: ${AREAL_CONFIG_FILE}"
fi

MASTER_PORT=${MASTER_PORT:-6000}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
EXPORT_HF=${EXPORT_HF:-1}
EXPORT_STEPS=${EXPORT_STEPS:-all}
EXPORT_EOS_TOKEN_IDS=${EXPORT_EOS_TOKEN_IDS:-}
DEPS_OVERLAY=${DEPS_OVERLAY:-}
if [ -n "${DEPS_OVERLAY}" ] && [ ! -d "${DEPS_OVERLAY}" ]; then
    fail "DEPS_OVERLAY=${DEPS_OVERLAY} is not a directory"
fi

export PYTHONPATH="${AREAL_ROOT}:${PYTHONPATH:-}${DEPS_OVERLAY:+:${DEPS_OVERLAY}}"
export AREAL_SPMD_MODE=1
export AREAL_DIR="${AREAL_ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# No egress on the training partition: keep every tracker disabled/local.
export WANDB_MODE=disabled
export SWANLAB_MODE=disabled
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

ulimit -n 65536 || true
mkdir -p "${TRAIN_WORK_DIR}" || fail "cannot create TRAIN_WORK_DIR: ${TRAIN_WORK_DIR}"

OVERRIDES=()
while IFS= read -r line || [ -n "${line}" ]; do
    line="${line%%$'\r'}"
    case "${line}" in
        ''|'#'*) continue ;;
    esac
    OVERRIDES+=("${line}")
done < "${ARGS_FILE}"

if [ "${#OVERRIDES[@]}" -eq 0 ] && [ -z "${AREAL_CONFIG_FILE}" ]; then
    fail "launch args file declares no overrides and AREAL_CONFIG_FILE is unset: ${ARGS_FILE}"
fi

# --------------------------------------------------------------------------
# Fail-fast preflight on the frozen launch spec
#
# Validate topology (cluster.n_nodes, cluster.n_gpus_per_node, actor.backend),
# closed-cluster defaults (trackers disabled, recover disabled, scheduler null),
# saver reachability, and dataset/manifest consistency before torchrun starts.
# --------------------------------------------------------------------------

RESOLVED_META=$(python3 - "${ARGS_FILE}" "${AREAL_CONFIG_FILE}" \
    "${NODE_COUNT}" "${GPUS_PER_NODE}" "${TRAIN_WORK_DIR}" \
    "${BASE_MODEL_PATH:-}" "${RECIPE_MANIFEST:-}" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

from omegaconf import OmegaConf

(
    args_file,
    config_file,
    node_count_s,
    gpus_per_node_s,
    train_work_dir,
    base_model_path,
    recipe_manifest,
) = sys.argv[1:8]
node_count = int(node_count_s)
gpus_per_node = int(gpus_per_node_s)
expected_world_size = node_count * gpus_per_node

overrides = []
seen_keys = set()
with open(args_file, "r", encoding="utf-8") as handle:
    for line_no, raw in enumerate(handle, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SystemExit(f"{args_file}:{line_no}: override must be key=value, got {line!r}")
        key = line.split("=", 1)[0].lstrip("+~")
        if key in seen_keys:
            raise SystemExit(f"{args_file}:{line_no}: duplicate override key {key!r}")
        seen_keys.add(key)
        overrides.append(line)

if config_file:
    base_cfg = OmegaConf.load(config_file)
else:
    base_cfg = OmegaConf.create({})
dot_cfg = OmegaConf.from_dotlist([item.lstrip("+") for item in overrides])
merged = OmegaConf.merge(base_cfg, dot_cfg)
cfg = OmegaConf.to_container(merged, resolve=True)
if not isinstance(cfg, dict):
    raise SystemExit("merged AReaL config is not a mapping")


def get(dotted: str, default=None):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


required_keys = (
    "experiment_name",
    "trial_name",
    "actor.path",
    "actor.backend",
    "tokenizer_path",
    "cluster.fileroot",
    "cluster.n_nodes",
    "cluster.n_gpus_per_node",
    "train_dataset.path",
    "train_dataset.batch_size",
    "total_train_epochs",
)
missing = [k for k in required_keys if get(k) in (None, "")]
if missing:
    raise SystemExit("missing required AReaL config keys: " + ", ".join(missing))

# Topology gate
cfg_nodes = int(get("cluster.n_nodes"))
cfg_gpus = int(get("cluster.n_gpus_per_node"))
if cfg_nodes != node_count or cfg_gpus != gpus_per_node:
    raise SystemExit(
        f"cluster topology ({cfg_nodes}x{cfg_gpus}) does not match scheduler "
        f"allocation ({node_count}x{gpus_per_node}); re-freeze the launch spec."
    )

backend_spec = str(get("actor.backend"))
if ":" not in backend_spec:
    raise SystemExit(
        f"actor.backend must include an explicit backend:parallelism spec "
        f"(e.g. fsdp:d{expected_world_size}p1t1), got {backend_spec!r}"
    )
backend_name, parallel_part = backend_spec.split(":", 1)
if backend_name not in ("fsdp", "megatron", "archon"):
    raise SystemExit(
        f"unsupported actor.backend {backend_name!r}; expected fsdp, megatron, or archon"
    )
# Validate simple d<N>p<N>t<N>c<N> specs against world_size; skip complex folded specs
# that carry '|' (those are validated by AReaL's ModelAllocation parser).
if "|" not in parallel_part:
    dims = dict(re.findall(r"([dptc])(\d+)", parallel_part))
    if dims:
        spec_world = 1
        for k in ("d", "p", "t", "c"):
            if k in dims:
                spec_world *= int(dims[k])
        if spec_world != expected_world_size:
            raise SystemExit(
                f"actor.backend={backend_spec!r} allocates {spec_world} GPUs, "
                f"which does not match {node_count}x{gpus_per_node}={expected_world_size}. "
                "Re-freeze the launch spec for this topology."
            )

# Closed-cluster and non-resume gates
scheduler_type = get("scheduler.type")
if scheduler_type is not None:
    raise SystemExit(
        f"scheduler.type must be null in SPMD mode, got {scheduler_type!r}"
    )

recover_mode = str(get("recover.mode", "disabled"))
if recover_mode not in ("disabled", "off"):
    raise SystemExit(
        f"recover.mode must be disabled/off so each iteration trains from its "
        f"frozen base model, got {recover_mode!r}"
    )

for tracker in ("wandb", "swanlab", "trackio"):
    mode = str(get(f"stats_logger.{tracker}.mode", "disabled"))
    if mode != "disabled":
        raise SystemExit(
            f"stats_logger.{tracker}.mode must be disabled on a closed cluster, got {mode!r}"
        )

# Base model consistency
actor_path = str(get("actor.path"))
tokenizer_path = str(get("tokenizer_path"))
if base_model_path:
    if actor_path != base_model_path:
        raise SystemExit(
            f"actor.path {actor_path} differs from BASE_MODEL_PATH {base_model_path}"
        )
    if tokenizer_path != base_model_path:
        raise SystemExit(
            f"tokenizer_path {tokenizer_path} differs from BASE_MODEL_PATH {base_model_path}"
        )
if not os.path.isfile(os.path.join(actor_path, "config.json")):
    raise SystemExit(f"no config.json under actor.path: {actor_path}")

# Fileroot and saver checks
fileroot = Path(str(get("cluster.fileroot"))).resolve()
work_dir_path = Path(train_work_dir).resolve()
try:
    fileroot.relative_to(work_dir_path)
except ValueError:
    raise SystemExit(
        f"cluster.fileroot ({fileroot}) must live under TRAIN_WORK_DIR ({work_dir_path})"
    )
if fileroot.name.startswith("hf-"):
    raise SystemExit(
        f"cluster.fileroot ({fileroot}) must not start with 'hf-' (collides with monitor glob)"
    )

saver_fileroot = get("saver.fileroot")
if saver_fileroot is not None and Path(str(saver_fileroot)).resolve() != fileroot:
    raise SystemExit(
        f"saver.fileroot ({saver_fileroot}) differs from cluster.fileroot ({fileroot})"
    )
if (
    get("saver.freq_epochs") is None
    and get("saver.freq_steps") is None
    and get("saver.freq_secs") is None
):
    raise SystemExit(
        "saver.freq_epochs, saver.freq_steps, and saver.freq_secs are all unset; "
        "AReaL would finish without writing any HF checkpoint"
    )

# Dataset path & manifest cross-check
dataset_path = str(get("train_dataset.path"))
if not os.path.isdir(dataset_path):
    raise SystemExit(f"train_dataset.path does not exist as a directory: {dataset_path}")
lower_ds = dataset_path.lower()
for builtin in (
    "gsm8k",
    "clevr_count_70k",
    "geometry3k",
    "virl39k",
    "hh-rlhf",
    "torl_data",
    "dapo-math-17k",
):
    if builtin in lower_ds:
        raise SystemExit(
            f"train_dataset.path {dataset_path} contains built-in keyword {builtin!r}"
        )
if re.search(r"(?:^|[/_\-.])swe(?:[/_\-.]|$)", lower_ds):
    raise SystemExit(
        f"train_dataset.path {dataset_path} matches built-in SWE path pattern"
    )

if recipe_manifest:
    with open(recipe_manifest, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    out = manifest.get("output", {})
    if out.get("path") and os.path.realpath(out["path"]) != os.path.realpath(dataset_path):
        raise SystemExit(
            f"train_dataset.path {dataset_path} != manifest output {out.get('path')}"
        )
    manifest_rows = out.get("rows")
    batch_size = int(get("train_dataset.batch_size"))
    if isinstance(manifest_rows, int) and manifest_rows < batch_size:
        raise SystemExit(
            f"dataset has {manifest_rows} rows < train_dataset.batch_size {batch_size}; "
            "drop_last=True would execute 0 steps"
        )

print(
    json.dumps(
        {
            "fileroot": str(fileroot),
            "experiment_name": str(get("experiment_name")),
            "trial_name": str(get("trial_name")),
            "actor_backend": backend_spec,
        }
    )
)
PY
) || fail "AReaL launch spec preflight failed"

FILEROOT=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["fileroot"])' "${RESOLVED_META}")
EXPERIMENT_NAME=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["experiment_name"])' "${RESOLVED_META}")
TRIAL_NAME=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["trial_name"])' "${RESOLVED_META}")

echo "AREAL_ROOT=${AREAL_ROOT}"
echo "AREAL_ENTRYPOINT=${AREAL_ENTRYPOINT}"
echo "AREAL_SPMD_MODE=${AREAL_SPMD_MODE}"
echo "topology: ${NODE_COUNT} nodes x ${GPUS_PER_NODE} GPUs, node_rank=${NODE_RANK}"
echo "fileroot: ${FILEROOT} (experiment=${EXPERIMENT_NAME}, trial=${TRIAL_NAME})"
[ -n "${AREAL_CONFIG_FILE}" ] && echo "config_file: ${AREAL_CONFIG_FILE}"
printf 'override: %s\n' "${OVERRIDES[@]}"

CMD_ARGS=()
if [ -n "${AREAL_CONFIG_FILE}" ]; then
    CMD_ARGS+=(--config "${AREAL_CONFIG_FILE}")
fi
CMD_ARGS+=("${OVERRIDES[@]}")

set +e

torchrun \
    --nproc-per-node="${GPUS_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --nnodes="${NODE_COUNT}" \
    --node_rank="${NODE_RANK}" \
    --tee 3 \
    "${AREAL_ENTRYPOINT}" \
    "${CMD_ARGS[@]}"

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
        --fileroot "${FILEROOT}"
        --experiment-name "${EXPERIMENT_NAME}"
        --trial-name "${TRIAL_NAME}"
        --steps "${EXPORT_STEPS}"
    )
    if [ -n "${BASE_MODEL_PATH:-}" ]; then
        EXPORT_ARGS+=(--base-model "${BASE_MODEL_PATH}")
    fi
    for token_id in ${EXPORT_EOS_TOKEN_IDS}; do
        EXPORT_ARGS+=(--eos-token-id "${token_id}")
    done

    echo "exporting HuggingFace checkpoint(s) from ${FILEROOT}"
    python3 "${EXPORT_ARGS[@]}"
    export_exit_code=$?
    chmod -R a+rX "${TRAIN_WORK_DIR}" 2>/dev/null || true
    echo "export exit status: ${export_exit_code}"
    if [ "${export_exit_code}" -ne 0 ]; then
        echo "HuggingFace export failed; failing the job so the monitor can classify it" >&2
        exit "${export_exit_code}"
    fi
fi

exit "${cmd_exit_code}"
