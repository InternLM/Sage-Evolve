# Adding a framework backend

`oss-sft-runner` keeps one shared contract (resolve inputs → inspect model →
pin surface → convert recipe → resolve resources → freeze → submit once →
export a monitorable checkpoint → record) and one reference file per framework.
Adding a framework means answering the questions below with evidence from a
real checkout, not extending the skill's control flow.

A new backend is ready when `references/<framework>.md` answers all of these
and `SKILL.md`'s framework table lists it.

## 1. Surface identity

- Entrypoint module or script, and the exact launcher (`torchrun` topology
  flags for this cluster: `--nproc-per-node`, `--master_addr`, `--nnodes`,
  `--node_rank`).
- Config mechanism (hydra overrides, YAML file, CLI flags) and the config file
  that defines the legal keys.
- How to read the version and commit from a checkout.
- Which surfaces are *rejected* and why. A Ray-driver or in-process launcher
  whose job identity is not the submitted scheduler job breaks the shared
  monitoring contract and must be excluded explicitly.

## 2. Data contract

- Native training format, and the converter that produces it from the frozen
  JSONL recipe. Ship the converter under `scripts/`; the recipe is immutable
  and the conversion must be a separate, manifested artifact.
- How the framework derives supervision from the records: which turns get loss,
  whether a chat template is applied, and what happens to a separate
  reasoning field.
- What the converter must **block** on rather than approximate — any recipe
  property the stock data path cannot honor.
- Length handling: the key that bounds sequence length and the behavior on
  overflow.

## 3. Scientific knobs

- The override names for global batch size, micro batch, epochs/steps, learning
  rate and schedule, seed, dtype, gradient checkpointing, and parallelism.
- Which keys encode the **topology** (node/GPU counts) inside the training
  config. These make a resource fallback a re-freeze rather than a
  submission-side edit.
- Defaults that must be overridden for a closed cluster: network loggers,
  auto-resume, checkpoint retention.

## 4. Checkpoint export

The engine-owned train monitor
(`src/monitoring/train_monitor.py`) is the fixed end of the contract. On
scheduler success it requires, under the submission's `work_dir`:

- at least one directory matching `hf-*`, named `hf-<step>` for the step to be
  parsed;
- `config.json`, `tokenizer_config.json`, `tokenizer.json` inside it;
- `model.safetensors.index.json` with a non-empty `weight_map` whose every
  shard exists and is non-empty;
- no `.tmp` / `.partial` / `.incomplete` files inside it.

So each backend reference must state:

- the framework's native checkpoint layout;
- the merge/export command that reaches the layout above;
- that the export runs on `NODE_RANK==0` after training succeeds, is **fatal**
  on failure, stages into a non-matching directory name, and renames into
  place;
- how the exported stop contract (`generation_config.json`) is established.

## 5. Preflight and wiring

- Which `inputs.training.*` fields the framework needs. Add framework-specific
  requirements to `script/stage_preflight.py`'s `training_checks` rather than
  asserting them only inside the skill, so a misconfigured campaign fails
  before an agent is started.
- Register the framework in `src/core/stages.py`'s `TRAINING_FRAMEWORK_SKILLS`
  so `inputs.training.framework` routes the `sft_runner` stage to the skill
  that owns it. See [`docs/training-frameworks.md`](../../../docs/training-frameworks.md).
- Document the fields in `examples/README.md` and ship a worked campaign
  example.

## What not to do

- Do not add framework branches to `SKILL.md`'s shared steps. If a framework
  needs a different control flow rather than different values, that is a signal
  it needs its own skill.
- Do not weaken the submission or monitoring contract to fit a framework. The
  adapter belongs in the generated run script, inside the job.
- Do not carry a config key from memory or from another checkout's
  documentation. Every key in a reference file must be verifiable in the
  config file of the checkout being pinned.
