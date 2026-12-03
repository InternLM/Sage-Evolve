# DiscoX

DiscoX is the ByteDance-Seed benchmark for discourse-level and expert-domain
Chinese-English translation. The released set contains 200 long-form items,
including 100 English-to-Chinese and 100 Chinese-to-English tasks across
academic, humanities, social-science, news, applied and literary domains.

Official sources:

- Dataset: <https://huggingface.co/datasets/ByteDance-Seed/DiscoX>
- Code: <https://github.com/ByteDance-Seed/DiscoX>
- Project page: <https://randomtutu.github.io/DiscoX/>
- Paper: <https://arxiv.org/abs/2511.10984>

The preparation script pins the Hugging Face file to revision
`f6d3d51d0c37ed9052ff65e78bf6cd55b815c2aa` and verifies its SHA-256 before
creating the prepared JSONL.

The official release is a JSON array with `prompt`, `ori_text`,
`reference_list`, `prompt_id`, and domain fields. `scripts/prepare_discox.py`
downloads it into the configured `DATA_ROOT`, records a SHA-256 checksum, and
converts it to JSONL. The runner maps `prompt` to the rollout input and
`reference_list` to the judge's reference field. The reference list contains
expert checkpoints (for example terminology and named-entity requirements),
so it is supplied to an independent judge together with the source prompt and
candidate translation.

DiscoX scoring is restricted to the official Metric-S runner described below.
The generic `self_eval.py` and `rerun_judge.py` entry points reject `dataset_id`
`DiscoX`, so a single-call 0-to-1 estimate cannot be accidentally reported as
the paper's score. The `discox.json` file supplies the pinned dataset and judge
endpoint settings consumed by the official runner; its generic prompt fields
are not the Metric-S implementation.

For paper-compatible scoring, use `scripts/discox_metric_s.py` on an existing
rollout artifact. It pins and verifies the official prompt source, runs the
official ten-stage workflow (instruction check; four initial judges;
de-duplication; four final judges), and applies the official deterministic
60/20/20 error deductions. The main paper table uses `gemini-2.5-pro` as judge,
`temperature=0`, and `top_p=0.7`; the script fixes those sampling values. For
example:

```bash
python skills/oss-eval-runner/scripts/discox_metric_s.py \
  --config skills/oss-eval-runner/configs/shared.json \
  --dataset-config skills/oss-eval-runner/configs/datasets/discox.json \
  --rollouts /absolute/path/to/rollouts.jsonl \
  --output-dir /absolute/path/to/new_metric_s_run \
  --dry-run
```

Remove `--dry-run` only after checking the frozen candidate-model identity and
hashes. A valid nonzero item uses ten judge requests, so a full 200-item run is
substantially more expensive than the generic judge.

Prepare the data with:

```bash
python skills/oss-eval-runner/scripts/prepare_discox.py \
  --data-root ./dataset
```

DiscoX 的 judge 使用 Gemini 原生 `generateContent` 协议，而不是
OpenAI-compatible `/chat/completions`。配置中的 `judge.api_base` 不包含
`?key=`，runner 会从 `configs/secrets.json` 的 `shared_eval` 读取 key 并作为查询参数发送；因此不要
把 key 写入 JSON 或命令行。Gemini endpoint 不提供 `/models`，正式运行时无需
额外调用 judge 的 model discovery。

The dataset is CC-BY-4.0 according to the upstream dataset card. Preserve the
upstream attribution and verify the current license before redistributing the
downloaded files.
