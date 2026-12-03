#!/usr/bin/env bash
set -a
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${DATA_TOKENS_ENV:-}" ] && [ -f "${DATA_TOKENS_ENV}" ]; then
  . "${DATA_TOKENS_ENV}"
elif [ -f "${SKILL_DIR}/secrets/local_tokens.env" ]; then
  . "${SKILL_DIR}/secrets/local_tokens.env"
fi
export KAGGLE_CONFIG_DIR="${SKILL_DIR}/secrets/kaggle"
set +a
