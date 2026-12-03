---
name: oss-eval-runner
description: Run a dataset-gated self evaluation by calling a configured rollout service and judge service. Evaluates trained checkpoints or target models on allowlisted benchmarks and produces auditable eval records and raw results.
---

# OSS Eval Runner

Run a reproducible self evaluation only when the exact dataset identifier
appears in the configured `enabled_datasets` allowlist. A non-match is a clean,
auditable skip and must make zero API requests.

Use the bundled `scripts/self_eval.py`; do not reimplement its request, retry,
redaction, sampling, or result-accounting logic. Read
[`references/config-and-data.md`](references/config-and-data.md) for the common
configuration and input contract. Dataset-specific preparation and scoring
rules are documented separately:

DiscoX is an exception to the generic workflow: always use
`scripts/discox_metric_s.py`. The generic `self_eval.py` and `rerun_judge.py`
entry points reject DiscoX so that non-paper-compatible single-call scores are
not produced. SummHay is the same kind of exception: always use
`scripts/summhay_run.py` (official per-insight GPT-4o coverage + citation-F1,
3-run average); `self_eval.py` and `rerun_judge.py` reject SummHay for the
same reason. DiverseSumm is likewise an exception: always use `scripts/diversesumm_eval.py` (official per-story Coverage-Likert judge prompt built verbatim from the checksummed prompt-figure text); `self_eval.py` and `rerun_judge.py` reject DiverseSumm for the same reason.
LIFBench is the same kind of exception: always
use `scripts/lifbench_run.py` + `scripts/lifbench_eval.py` (official rule-based
ARS scoring, no LLM judge, official per-task decode budget); `self_eval.py`,
`rerun_judge.py` and `redo_rollout.py` reject LIFBench for the same reason.
LongGenBench is the same kind of exception: always use
`scripts/longgenbench_run.py` + `scripts/longgenbench_eval.py` (official
check-based Completion Rate + per-check yes/no accuracy, Llama-3.3-70B 3-shot;
headline STIC-1); `self_eval.py`, `rerun_judge.py` and `redo_rollout.py` reject
LongGenBench for the same reason.
CodeMMLU is the same kind of exception: always use
`scripts/codemmlu_run.py` + `scripts/codemmlu_eval.py` (official rule-based
multiple-choice answer-letter extraction, no LLM judge; headline micro accuracy
with per-subset breakdown always reported). Its **default config scores a frozen
3,000-item subset** so numbers are comparable across models; use
`configs/datasets/codemmlu_full.json` for the full 19,878-item,
leaderboard-comparable scope. `self_eval.py`, `rerun_judge.py` and
`redo_rollout.py` reject CodeMMLU for the same reason.

For adding a new dataset, follow the [dataset onboarding module](references/dataset-onboarding.md).

| Dataset ID | Reference |
| --- | --- |
| `AA-LCR` | [`references/aa-lcr.md`](references/aa-lcr.md) |
| `HardMTBench` | [`references/hardmtbench.md`](references/hardmtbench.md) |
| `DiscoX` | [`references/discox.md`](references/discox.md) |
| `SummHay` | [`references/summhay.md`](references/summhay.md) |
| `DiverseSumm` | [`references/diversesumm.md`](references/diversesumm.md) |
| `LIFBench` | [`references/lifbench.md`](references/lifbench.md) |
| `LongGenBench` | [`references/longgenbench.md`](references/longgenbench.md) |
| `CodeMMLU` | [`references/codemmlu.md`](references/codemmlu.md) |
| `IFMTBench` | [`references/ifmtbench.md`](references/ifmtbench.md) |
| `AcademicEval` | [`references/academiceval.md`](references/academiceval.md) |
| `ResearchRubrics` | [`references/researchrubrics.md`](references/researchrubrics.md) |
| `MultiChallenge` | [`references/multichallenge.md`](references/multichallenge.md) |
| `SysBench` | [`references/sysbench.md`](references/sysbench.md) |

## Required inputs

- The shared configuration containing the dataset allowlist and common defaults.
- The rollout configuration selecting an API or an already deployed endpoint.
- One dataset configuration containing the dataset ID, input JSONL, judge policy,
  and any dataset-specific overrides.
- Credentials available to the runner according to the repository's credential
  setup.

Each input JSONL row must have a unique item ID and either `messages` or `prompt`.
Reference answers and additional fields depend on the selected dataset; use the
dataset reference above for those requirements.

## Preparing the rollout endpoint (deploy-then-eval or direct API)

The rollout endpoint comes from `rollout.json`. Both `mode: "api"` and
`mode: "deployment"` expose the same `api_base` + `model` fields; `mode` only
records where the endpoint came from.

Start from a single **target** and let the type of the target decide the
branch — do not ask the user which mode to use, detect it:

- if the target is an **absolute checkpoint path** (starts with `/`, `./`,
  `../`, `~`, or exists on disk) → the model must be **deployed locally first**
  (deployment branch);
- otherwise the target is a **model name** already served by an OpenAI-compatible
  API endpoint → **no deployment**, use it directly (direct-API branch).

`prepare_rollout.py` performs exactly this detection and enters the right
branch automatically; pass `--as name|path` only to override it.

**One-shot auto-routing (recommended).** `prepare_rollout.py` takes a single
target and picks the route by its type, writing a ready-to-use `rollout.json`:

- a **model name** (e.g. `Qwen/Qwen2.5-7B-Instruct`, `gpt-4o`) is routed to the
  configured OpenAI-compatible endpoint (`--api-base` or `EVAL_API_BASE`) and
  written as `mode: "api"`;
- an **absolute checkpoint path** starts a local vLLM or SGLang server via
  `skills/rollout-model-deployer/scripts/`, then writes `mode: "deployment"`.
  The served name defaults to the experiment directory (path with trailing
  timestamp and checkpoint segments stripped, e.g.
  `/path/to/my-sft-exp/20260910/hf-679` → `my-sft-exp`).

> **A local deployment holds GPUs and is NOT torn down automatically.** Once you
> have collected the final score from `eval_record.json`, stop the server using
> `rollout-model-deployer/scripts/stop_server.sh` (see *Tearing down the
> deployment after scoring* below). Direct-API runs deploy nothing and need no
> teardown.

```bash
# Model name -> OpenAI-compatible API (no local deployment)
python scripts/prepare_rollout.py gpt-4o --api-base https://api.openai.com/v1/chat/completions --output /abs/path/rollout.json

# Checkpoint path -> launch local vLLM (or --backend sglang) then bridge; --wait polls until ready
python scripts/prepare_rollout.py /abs/checkpoint/.../hf-679 --backend vllm --port 8000 --run-dir /abs/path/rollout_server --output /abs/path/rollout.json --wait
```

Useful flags: `--as name|path` forces the route; `--backend vllm|sglang` selects
the local serving engine; `--host` / `--port` / `--run-dir` configure the local
server; `--dry-run-deploy` prints the launch command without starting;
`--no-deploy` writes the deployment config without launching (for an
already-running service); `--deploy-name` overrides the derived name;
`--proxy-url` / `--api-base` override the endpoints; `--probe` requires the
model be present before writing. No credential is ever written into
`rollout.json` — the runner resolves any API key from `shared.json` or env vars.

The lower-level pieces below are what `prepare_rollout.py` orchestrates; use
them directly when you need finer control.

### Manual pieces

Two ways to obtain a rollout endpoint by hand:

**Direct API.** The model is already served (a name and an OpenAI-compatible
base URL are known). Point `rollout.json` at it directly, or generate it:

```bash
python scripts/rollout_from_deployment.py \
  --model <served-model-id> --api-base <https://host/v1> \
  --output /absolute/path/to/rollout.json
```

**Deploy first, then evaluate.** When only a checkpoint path is available,
launch a local vLLM or SGLang server with `$rollout-model-deployer` first;
deployment and evaluation are separate steps:

```bash
SKILL_DIR=/absolute/path/to/skills/rollout-model-deployer
DRY_RUN=1 DEPLOY_MODEL_NAME=<served-model-id> DEPLOY_MODEL_PATH=/absolute/checkpoint/dir \
  HOST=127.0.0.1 PORT=8000 RUN_DIR=/abs/path/rollout_server \
  bash "${SKILL_DIR}/scripts/start_vllm_server.sh"   # or start_sglang_server.sh; drop DRY_RUN and pass WAIT_READY=1 to launch
```

After the server is ready, bridge its `server.json` (or `--model` + `--api-base`)
into a rollout config:

```bash
python scripts/rollout_from_deployment.py \
  --registration-file /abs/path/rollout_server/server.json \
  --output /absolute/path/to/rollout.json --probe
```

`--probe` first calls `GET {api_base}/models` and refuses to write until the
model is present, so evaluation never starts against a not-yet-ready service.

It reuses `proxy_url` + `routed_model_id` only when `status` is `registered` or
`ready`. The bridge never writes credentials into `rollout.json`; the runner
resolves the shared credential from `shared.json`.

## Workflow

0. **Resolve the rollout target into `rollout.json` (auto-branch).** Take the
   one target the user gave (a model name or a checkpoint path) and run
   `prepare_rollout.py`; it detects the type and enters the matching branch
   — a checkpoint path is deployed via lmdeploy then bridged, a model name is
   pointed at the OpenAI-compatible endpoint. See *Preparing the rollout endpoint* above.

   ```bash
   # Deployment branch (checkpoint path): deploy + wait until registered
   python scripts/prepare_rollout.py /abs/checkpoint/.../hf-679 \
      --output /absolute/path/configs/rollout.json --wait
   # Direct-API branch (model name): no deployment
   python scripts/prepare_rollout.py glm-5.1 \
      --output /absolute/path/configs/rollout.json
   ```

   Skip this step only if a caller already handed you a ready `rollout.json`.

1. Freeze the input path and SHA-256, config path and SHA-256, dataset ID,
   rollout model, judge model, rubric, sampling seed, and sample limit.
2. Run a dry-run first. It validates all selected rows and prints the trigger
   decision and request plan without creating output files or calling an API:

   ```bash
   python scripts/self_eval.py \
      --config /absolute/path/shared_config.json \
      --dataset-config /absolute/path/datasets/my_dataset.json \
      --rollout-config /absolute/path/configs/rollout.json \\
      --output-dir /absolute/path/to/iteration/results/self_eval \
      --dry-run
   ```

   **Unless the user explicitly gives an output directory, do NOT pass `--output-dir`** — leave it off so the run lands in the canonical fallback location described under “Outputs and reporting” below. Only pass it when the user names a specific path.

3. Inspect the dry-run dataset match, hashes, sample count, endpoint hosts, and
   exact model IDs. Resolve any mismatch before a real run.
4. For a real run, use the same command without `--dry-run`. The runner checks
   `/models`, dynamically distributes selected JSONL rows with the PDP DiskMQ
   strategy, performs rollout calls, sends successful candidates to the judge,
   and writes immutable artifacts. Use `--skip-model-check` only when a known
   compatible API does not implement `/models`; record that exception.
5. When a run ends `partial`, prefer `python3 scripts/redo_rollout.py --from
   <partial-run-dir> --auto` to heal only the failed items (already-succeeded items
   are reused verbatim at zero API cost, each round written to a new immutable
   `-redo<N>` directory) rather than re-running the whole dataset by hand; `--auto`
   loops until `coverage==1.0` or the hard cap of 3 redo rounds. Only if 3 redo
   rounds still leave it incomplete, retry from scratch into a fresh full run
   directory; if repeated from-scratch retries still fail, stop and report `failed`.

The runner refuses to overwrite an existing output directory. Choose a new
run directory for a retry so raw evidence remains immutable.



## Outputs and reporting

Each run writes these artifacts:

- `run_manifest.json`: frozen identities, hashes, selection, endpoints (without
  secrets), model IDs, and generation/judge settings.
- `rollouts.jsonl`: per-item request payload, raw response, extracted candidate,
  attempts, timing, and error state.
- `judgments.jsonl`: judge request, raw response, parsed score/verdict/reason,
  attempts, timing, and error state.
- `eval_record.json`: status, coverage, pass rate, mean score, failure counts,
  and artifact paths.
- `progress.log`: a human-readable, live progress file — a header (benchmark,
  candidate model, judge, total items, start time) followed by one line per item
  (`[HH:MM:SS] <k/total> <run-label> item=<id> <phase> <OK|FAIL> (<s>) ok=N fail=M`).
  `tail -f <output-dir>/progress.log` monitors a run in flight: how far it has
  gotten, which items passed or failed, and per-item timing. The judge counter is
  the authoritative denominator (`items × runs`); rollout keeps a separate counter.
  When the run finishes, a `# ==== RESULT ====` footer is appended at the end of
  the file — an English summary rendered from `eval_record.json` (status, coverage,
  the leaderboard-comparable score, per-axis/-domain breakdown, timing, and token
  usage), so `tail`-ing to the bottom shows the final score without opening the
  JSON. Right under `Status` it always reports `# Failures : N` (失败个数 = items
  the rollout or judge could not score, each counted as 0 in the constant
  denominator). The Failures line also splits the count by stage —
  `# Failures : N  (rollout R, judge J)` — so you can tell candidate-generation
  failures apart from judge-side failures. When the record carries the tallies it
  then reports `# Truncated : N` (超长截断个数 = candidate rollouts cut off at the
  token limit but kept and judged on their partial text) and, if any item failed,
  a `# Fail reasons :` block listing each distinct error (e.g. an HTTP 400 from
  the judge endpoint) with its count, most frequent first — all read from the
  per-row `error` strings already in the record, no extra requests. A multi-run
  average writes one `# ==== RESULT (mean of N runs) ====` footer with
  `mean ± stdev` and a per-run line each; its Failures/Truncated/reason lines are
  summed and merged across the runs.

`--output-dir` is optional. When omitted, the runner writes to
`./self-eval_results/eval_report/<benchmark>/<model-id>-<benchmark>-<YYYYMMDD>-v<N>`,
the canonical location to inspect a run's rollouts, judgments, and eval_record.
`<benchmark>` is the `dataset_id`; `<model-id>` is taken directly from
`config["rollout"]["model"]` — the checkpoint folder name for a deployment run
(e.g. `my-sft-exp`) or the served model
name for an API run (e.g. `qwen2.5-7b-instruct`); `<YYYYMMDD>` is the run
date. `<N>` starts at `1` and auto-increments to `max+1` over any existing
`<model-id>-<benchmark>-<YYYYMMDD>-v*` in that directory, so the chosen directory
never already exists. All segments pass through `safe_name()` (`/`, spaces, `:`
→ `_`). Example:
`my-sft-exp-MultiChallenge-20260922-v1`.

For a multi-run average (`--runs N`, default `1`), all N runs share one
top-level `progress.log` whose denominator is `items × runs`, so a single
`tail -f` tracks the whole `1/(items×N) … (items×N)/(items×N)` sweep across
runs (each line tagged `run1`, `run2`, …); per-run artifacts still land under
`run_1/`, `run_2/`, …, and the pooled `eval_record.json` sits at the top level.
If any run finishes non-`succeeded`, sample-level auto-redo is OFF by
default (`MAX_REDO_ROUNDS = 0` in each orchestrator, and `max_rounds=0`
on the generic `self_eval.py` path): the run’s
`partial` record (partial score + failed-item list) is kept as-is and the
pooled average uses it directly. Set `MAX_REDO_ROUNDS > 0` (LIFBench:
`--max-redo-rounds N`) to re-enable redoing only the failed samples
(reusing the succeeded ones); the pooled average then uses that run’s
final redone record rather than its partial one.
The redo’s per-item lines go to each `run_k-redo<N>/progress.log`, so the
shared top-level `items × runs` denominator stays authoritative; the run’s
per-run footer line is tagged `(redo×N)`. (DiscoX is rejected by the redo
tool and never averaged; SummHay redoes its failed candidate rollouts
inside `summhay_run.py`.)

`run_manifest.json` freezes the input, shared config, dataset config, and
rollout config hashes. A non-allowlisted dataset produces only the manifest and
`eval_record.json` with `status: skipped` and zero requests.

Report success only when `eval_record.status` is `succeeded` and coverage is
`1.0`; preserve failed artifacts and keep transport, parsing, truncation, and
missing-judge failures separate from model scores.


## Tearing down the deployment after scoring

A deployment-branch run (checkpoint path → local vLLM or SGLang server)
leaves a local vLLM or SGLang inference server running and holding GPUs.
The evaluation runner does **not** tear it down automatically when evaluation
finishes, so **after you have read the final score from `eval_record.json` you
must stop it** to release the GPUs — this teardown is a required step of every
deployment-branch run, not an optional cleanup. Direct-API runs deploy nothing
and need no teardown.

`start_vllm_server.sh` and `start_sglang_server.sh` record the process PID in
`<run-dir>/server.pid` and metadata in `<run-dir>/server.json`. Stop the server
cleanly with `rollout-model-deployer/scripts/stop_server.sh`:

```bash
SKILL_DIR=/absolute/path/to/skills/rollout-model-deployer
bash "${SKILL_DIR}/scripts/stop_server.sh" --run-dir /abs/path/rollout_server
```

The script sends `SIGTERM` to the server process group, escalates to `SIGKILL`
only after `--timeout` seconds if needed, removes `server.pid`, and marks
`server.json` as `stopped`.
