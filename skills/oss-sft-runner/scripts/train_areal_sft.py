#!/usr/bin/env python3
"""Frozen SPMD SFT entrypoint for AReaL.

AReaL ships ``SFTTrainer`` as a Python class (``areal/trainer/sft_trainer.py``)
rather than a ``python -m`` CLI, so every official SFT example is a thin script
that loads ``SFTConfig``, builds the dataset, and runs ``SFTTrainer``. This
script is the frozen, iteration-owned equivalent for ``oss-sft-runner``.

It enforces SPMD execution (``AREAL_SPMD_MODE=1`` under ``torchrun``) so that
the training processes live directly inside the launched process group rather
than being delegated to an external Ray/Slurm scheduler.

Config loading:
- If ``--config <yaml>`` is passed, forwards ``argv`` directly to AReaL's
  ``load_expr_config(argv, SFTConfig)``.
- Otherwise, treats ``argv`` as OmegaConf dotlist overrides (``key=value``),
  writes them to a process-local temporary YAML file, and hands that file to
  AReaL's ``load_expr_config(["--config", tmp_yaml], SFTConfig)`` so the exact
  upstream validation, legacy-key checks, ``name_resolve`` setup, and rank-0
  config dump all execute unchanged.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.utils.environ import is_single_controller
from areal.utils.hf_utils import load_hf_tokenizer


def _load_config(argv: list[str]) -> SFTConfig:
    has_config_flag = any(
        arg == "--config" or arg.startswith("--config=") for arg in argv
    )
    if has_config_flag:
        config, _ = load_expr_config(argv, SFTConfig)
        return config

    if not argv:
        raise SystemExit(
            "train_areal_sft.py requires --config <yaml> or key=value overrides"
        )

    dot_cfg = OmegaConf.from_dotlist(argv)
    with tempfile.TemporaryDirectory(prefix="areal_sft_cfg_") as tmp_dir:
        tmp_yaml = Path(tmp_dir) / "areal_sft.yaml"
        tmp_yaml.write_text(OmegaConf.to_yaml(dot_cfg), encoding="utf-8")
        config, _ = load_expr_config(["--config", str(tmp_yaml)], SFTConfig)
    return config


def main(argv: list[str]) -> int:
    if is_single_controller():
        raise SystemExit(
            "AREAL_SPMD_MODE=1 is required: oss-sft-runner runs AReaL under "
            "torchrun inside the launched process group and forbids "
            "single-controller schedulers (local/ray/slurm)."
        )

    config = _load_config(argv)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    train_dataset = get_custom_dataset(
        split="train",
        dataset_config=config.train_dataset,
        tokenizer=tokenizer,
    )
    valid_dataset = None
    if config.valid_dataset is not None and config.valid_dataset.path:
        valid_dataset = get_custom_dataset(
            split="test",
            dataset_config=config.valid_dataset,
            tokenizer=tokenizer,
        )

    with SFTTrainer(
        config, train_dataset=train_dataset, valid_dataset=valid_dataset
    ) as trainer:
        trainer.train()

    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main(sys.argv[1:]))
