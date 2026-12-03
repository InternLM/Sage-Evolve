# Contributing to Sage Evolve

Thank you for your interest in contributing to **Sage Evolve**!

Sage Evolve is split into two orthogonal layers:

1. **Orchestration engine (`src/`)** — zero-dependency Python 3.11+ code owning the 7-stage workflow, state machine, resumable recovery, audit trail, and output contract gates.
2. **Domain skills (`skills/<name>/`)** — self-contained `SKILL.md` + `scripts/` + `references/` packages executed by isolated agent invocations.

Keeping these two layers decoupled is the core architectural invariant: do not hardcode training, evaluation, or data-processing logic into `src/`, and do not duplicate stage scheduling or state transitions inside `skills/`.

## Development Setup

```bash
git clone <repo-url>
cd sageevolve-oss
pip install -e ".[dev]"
```

Python >= 3.11 is required. The core orchestration engine has zero third-party runtime dependencies.

## Common Contribution Paths

### 1. Adding a New Training Framework Backend
- Register the framework in `src/core/stages.py` (`TRAINING_FRAMEWORK_SKILLS`).
- Add framework-specific preflight checks in `script/stage_preflight.py` (`training_checks`).
- Add one self-contained reference doc under `skills/oss-sft-runner/references/<framework>.md` (keep reference docs strictly isolated — no cross-framework instructions) and matching converter/runner/exporter scripts under `skills/oss-sft-runner/scripts/`.
- Follow the contract in [`skills/oss-sft-runner/references/backend-contract.md`](skills/oss-sft-runner/references/backend-contract.md) and [`docs/training-frameworks.md`](docs/training-frameworks.md).

### 2. Adding or Updating an Agent Harness Adapter
- Implement the adapter under `src/harness/` and register it in `src/harness/registry.py`.
- Update harness config documentation in [`examples/README.md`](examples/README.md).

### 3. Adding or Improving a Domain Skill
- Place the skill under `skills/<skill-name>/` with `SKILL.md`, `scripts/`, and `references/`.
- Ensure all paths, hostnames, and credentials use `<PLACEHOLDER>` markers or environment variables — never commit real tokens, internal endpoints, or machine-specific paths.

## Pre-PR Verification Checklist

Before opening a pull request, run the following checks locally:

```bash
# 1. Python syntax check
python3 -m compileall -q src script skills

# 2. Shell script syntax check
bash -n script/*.sh skills/oss-sft-runner/scripts/templates/*.sh skills/rollout-model-deployer/scripts/*.sh

# 3. Validator unit tests
python3 -m unittest skills/sft-data-validator/scripts/test_validate_sft_jsonl.py

# 4. Dry-run CLI check
python3 -m src --help
```

## Pull Request Guidelines

- Keep PRs focused on a single concern (e.g., one backend fix, one skill improvement, or one engine bugfix).
- Update both `README.md` (English) and `README_zh.md` (Chinese) when changing user-facing CLI flags, supported frameworks, or repository layout.
- Confirm that no secrets, tokens, or private cluster hostnames are introduced.

## License

By contributing to Sage Evolve, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
