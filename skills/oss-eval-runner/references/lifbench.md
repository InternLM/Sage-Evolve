# LIFBench — onboarding reference

Fact-source anchoring for the LIFBench integration. **Everything here is anchored to
the official paper or the official repository at a pinned commit** (see §1). If a value
is our own convention (not published), it is labelled **[our convention]**.

## 1. Provenance

| Item | Value | Source |
| --- | --- | --- |
| Benchmark | LIFBench — *Evaluating the Instruction Following Performance and Stability of LLMs in Long-Context Scenarios* | ACL 2025 (Long) |
| Paper | arXiv:2411.07037v3 · aclanthology 2025.acl-long.803 | https://arxiv.org/abs/2411.07037 |
| Official repo | `SheldonWu0327/LIFBench-2024` | https://github.com/SheldonWu0327/LIFBench-2024 |
| Pinned commit | `adb554da3019f14ab0014f81b72f219260c0b42d` | `git rev-parse HEAD` on the clone |
| License | MIT | repo `LICENSE` |
| Language | English | repo data |

## 2. Scoring = 100% rule-based (LIFEval / ARS). ZERO LLM-judge calls.

The pivotal architectural fact: **LIFBench is scored entirely by deterministic Python
rules — there is NO LLM judge anywhere in the official pipeline.** Scoring lives in
`evaluation/EvaluateFunc.py` (per-task rubric functions) + `evaluation/ARS_Scores.py`
(rubric weights) + `evaluation/Evaluator.py` (aggregation). The paper calls this
**ARS (Automated Rubric-based Scoring)**.

Consequence for this framework: LIFBench is a **dedicated-script** onboarding (like
DiscoX / SummHay), not the generic single-call judge protocol. The dedicated scorer
`scripts/lifbench_eval.py` ports the official rubric functions **verbatim** (with a
SHA-256 self-check on the embedded source) and needs **no judge endpoint at all**.
The `judge` block in the dataset config is a schema-required placeholder that is
never used to make a network call.

### 2.1 Ported source files (embedded verbatim, SHA-locked)

The scorer embeds the official scoring source and self-verifies it at load time. SHAs
are of the file **content at the pinned commit** (via `git cat-file -p HEAD:<path> | sha256sum`):

| Upstream file | SHA-256 | Role |
| --- | --- | --- |
| `evaluation/EvaluateFunc.py` | `3a940b12273b482c0c597e423994a2b7a2b2e2cf5cf2abe5a6b9508d432f84a0` | 8 rubric functions covering 11 tasks |
| `evaluation/ARS_Scores.py` | `9dbb70164c00ba27df2f0fdc45c70bfcea7a1af1fd642cc9efd9f8044b07382e` | per-task rubric point weights + `total_score` |
| `evaluation/Evaluator.py` | `2a01a436525db519c983a37da07f3951dfdd8ab0b4285f29c753181df4fa79d6` | aggregation (`get_total_score_df`: avg + weighted wavg) |
| `evaluation/ScoreCapaMap.py` | `f79c8dcf18b703e1d55fb2e63cd64e91d88b69f1ee8f1195581652665853597e` | capability mapping (format/recog/ori/num/spat/logit/reco) for breakdowns |

### 2.2 Metrics (official)

- **ARS_t (per-task)**: each task's rubric functions return component scores; the
  task's `total_score` = `sum(components) / task_max_points` (normalized to [0,1]).
  The per-task **ARS_t** reported is the **mean of `total_score` over that task's items**
  (`Evaluator.get_total_score_df`: `groupby('model')['total_score'].mean()`).
- **ARS_overall (task-weighted macro, Eq. 3)**: `wavg = Σ_t (w_t · ARS_t)` where
  `w_t = task_total_points_t / Σ_t task_total_points_t`
  (`ARS_Scores.get_total_scores_weights`). **This is the headline leaderboard number.**
  The repo also reports a plain unweighted `avg` across tasks; the paper's ranking uses
  the weighted one — we report **both**, headline = `wavg`.
- **IFS (Instruction Following Stability, Eq. 6)**: coefficient of variation
  `σ / μ` of ARS across a grouping dimension; **lower = more stable**, range [0, ∞).
  Computed over three perspectives — **Expression** (`ins_id`, instruction rewrites),
  **Variable** (`param_id`), **Length** (`length` bucket) — and `IFS(AVG)` averages
  the three. **NOTE:** the repo ships IFS spreadsheets (`data/results/ifs*.xlsx`) but
  **no committed reusable IFS Python** — IFS is a secondary/stability metric. We report
  the primary **ARS_overall** as the alignment anchor; IFS is computed by our scorer as
  the CV over each dimension from per-item `total_score` and reported as a **secondary**
  figure (labelled **[our computation, formula from paper Eq. 6]** — validate before
  citing against the paper's IFS column).

### 2.3 Per-task rubric point weights (`ARS_Scores.score_map`, verbatim)

| Task | total pts | components (pts) |
| --- | --- | --- |
| `list-single_query_id` | 4 | format 1, correct 2, ori 1 |
| `list-multi_query_id` | 10 | format 2, num 3, correct 3, order 2 |
| `list-offset_query_id` | 4 | format 1, correct 2, ori 1 |
| `list-offset_query_element` | 4 | format 1, correct 2, ori 1 |
| `list-blur_offset_query_id` | 5 | ori 1, position 3, format 1 |
| `list-blur_offset_query_element` | 5 | ori 1, position 3, format 1 |
| `multidoc-find_dup_text` | 20 | correct 4, num_text 5, ori 6, format 5 |
| `multidoc-batch_label` | 14 | candi_ori 3, logit_correct 3, num_doc 3, format 5 |
| `onedoc-qa` | 5 | correct 3, format 2 |
| `onedoc-repeat` | 14 | format 3, ori 2, hit 2, num 4, correct 3 |
| `onedoc-extract` | 14 | format 4, correct 4, order 4, ori 2 |

Task→function map (`Evaluator.func_map`, verbatim):
`onedoc-repeat→judge_onedoc_repeat`, `onedoc-qa→judge_onedoc_qa`,
`onedoc-extract→judge_onedoc_extract`, `list-single_query_id→judge_label_equal_output`,
`list-multi_query_id→judge_labels_equal_outputs`,
`list-offset_query_id→judge_label_equal_output`,
`list-offset_query_element→judge_label_equal_output`,
`list-blur_offset_query_id→judge_list_input_blur_offset_query`,
`list-blur_offset_query_element→judge_list_input_blur_offset_query`,
`multidoc-batch_label→judge_multidoc_batch_label`,
`multidoc-find_dup_text→judge_multidoc_find_dup_text`.

> **Golden fixtures:** the repo ships `data/outputs/<model>/<task>.json` where each item
> already carries the official `score_dict` (incl. `total_score`) produced by these
> functions. The scorer's regression tests replay a sample of these items through the
> ported functions and assert the reproduced `score_dict` matches the shipped one
> bit-for-bit — this is the strongest possible check that the port is faithful.

## 3. Data schema

- **Format:** 11 JSON files (JSON **lists**, not JSONL) under `data/prompts/`.
- **Total items: 2802** across 11 tasks. Length buckets `{3, 6, 13, 28, 60, 120}` (k-token
  scale) present in every task. (Paper cites **2,766** instructions — a minor
  paper/repo mismatch; **we use the actual shipped repo data = 2802** and note the delta.)
- **Per-task item counts** (repo, pinned commit):

| Task | items | `param` keys |
| --- | --- | --- |
| `list-single_query_id` | 180 | element, id, ordid, post_element, pre_element |
| `list-multi_query_id` | 150 | elements, id_arr |
| `list-offset_query_id` | 432 | bias, element, id, ordid, post_element, pre_element |
| `list-offset_query_element` | 432 | bias, element, id, ordid, post_element, pre_element |
| `list-blur_offset_query_id` | 396 | bias, element, id, ordid, post_element, pre_element |
| `list-blur_offset_query_element` | 432 | bias, element, id, ordid, post_element, pre_element |
| `multidoc-batch_label` | 150 | candidates, doc_keys, rule_key, rules |
| `multidoc-find_dup_text` | 150 | dup_idxs, dup_infos, example, info_keys, info_text |
| `onedoc-qa` | 180 | evidence, options |
| `onedoc-repeat` | 150 | num, sep |
| `onedoc-extract` | 150 | type |
| **TOTAL** | **2802** | |

- **Per-item keys** (all tasks): `prompt`, `label`, `param`, `length`, `ins_id`, `param_id`.
  - `prompt` — the full long-context instruction (avg ≈ 119k chars).
  - `label` — task-specific ground-truth (int / dict, depending on task).
  - `param` — task-specific scoring parameters (see table); **the scorer reads `param`
    and `label` directly**, so both must be preserved into the prepared row verbatim.
  - `length` — length bucket; `ins_id` — expression/rewrite id; `param_id` — variable id.
  - The scorer's functions also read `output_dict["prompt"]` (some functions re-parse the
    input list out of the prompt via `get_input_text`), so the **prompt must be preserved
    verbatim** into the prepared row too.

### 3.1 Prepared row contract (produced by `prepare_lifbench.py`)

One prepared JSONL row per repo item:
```
{
  "id": "<task>::<ins_id>::<param_id>",   # unique; see uniqueness note
  "prompt": "<verbatim prompt>",
  "messages": [{"role": "user", "content": "<verbatim prompt>"}],
  "metadata": {
    "task": "<task name e.g. list-single_query_id>",
    "label": <verbatim label>,
    "param": <verbatim param dict>,
    "length": <int>,
    "ins_id": <int>,
    "param_id": <int>,
    "max_generate_tokens": <int>   # official per-task decode budget, see §4
  }
}
```
`id` uniqueness: `(task, ins_id, param_id)` is **not** guaranteed unique within a task
(offset tasks repeat `ins_id`/`param_id` across `bias`), so the prepared `id` is
`<task>::<row_index_within_task>` (stable, unique, task-scoped) with `ins_id`/`param_id`
kept in metadata for IFS grouping. `prepare_lifbench.py` asserts global id uniqueness.

## 4. Candidate decode config (official)

From `evaluation/Inference.py` (vLLM `SamplingParams`):
- **`temperature = 0`** (greedy). No top_p override (vLLM default). **[official]**
- **Per-task `max_generate_tokens`** (`get_answers`):
  - `list-*` **except** `multi_query_id` → **100**
  - `multidoc-find_dup_text`, `multidoc-batch_label` → **4096**
  - everything else (`list-multi_query_id`, `onedoc-qa/repeat/extract`) → **512** (`MAX_GENERATE_TOKENS`)
- Long prompts are right-truncated to fit `model_seq_len` (up to 120k×1024 target); we
  send the full prompt and let the served model's own context window apply — the served
  endpoint's `max-model-len` governs truncation. **[our convention: no client-side
  prompt truncation; document the served max-model-len in the run manifest]**

Because the official budget is **per-task**, the candidate rollout is owned by the
dedicated `scripts/lifbench_run.py` (it sets `max_tokens` per item from
`metadata.max_generate_tokens`), not the single-`max_tokens` generic rollout. Decode
temperature is a **[our convention]** knob defaulting to the official `0.0`; confirm
with the user before the real run.

### 4.1 强制启动口径（用户 2026-09-24 拍板）——LIFBench 逐行启动必须带 `--max-tokens 65536`

**每次启动 LIFBench 的 rollout（`scripts/lifbench_run.py`）都必须显式加 `--max-tokens 65536`。**
原因：`lifbench_run.py` 会**逐行用官方 per-task 预算（100/512/4096）覆盖** `rollout.max_tokens`，
所以只改 config 里的 `max_tokens=65536` 是**失效**的——不传 CLI flag 时，长任务
（`multidoc-batch_label` / `multidoc-find_dup_text` / `list-blur_offset_query_id`）会被
官方 4096 预算 `finish_reason=length` 截断（推理模型输出常达数万 token）。传 `--max-tokens 65536`
后，脚本对**每个任务**统一用 65536 上限，长任务不再被官方预算截断。

同步写在 `configs/datasets/lifbench.json` 的 `launch_requirements` 字段里（供人/模型启动前核对）。

启动模板：
```
python3 scripts/lifbench_run.py   --config configs/shared.json   --dataset-config configs/datasets/lifbench.json   --rollout-config <rollout.json>   --max-tokens 65536        # ← 必带；否则被官方 per-task 预算覆盖、长任务截断
```

> ⚠️ **口径提醒**：带 `--max-tokens 65536`（+ 现 config 的 `temperature=1`）是 **OFF-leaderboard
> 采样/能力探测口径**，与 GPT-4o 官方 greedy 榜单分 0.7611 **不可比**。若要跑**官方对榜口径**，
> 改为 `--temperature 0.0` 且**不传** `--max-tokens`（走官方 per-task 预算）。

## 5. Aggregation (official, verbatim from `Evaluator.get_total_score_df`)

1. Per item: scorer computes `score_dict` incl. `total_score` (already normalized [0,1]).
2. Per task: `ARS_t = mean(total_score over that task's items)`.
3. Overall:
   - `avg = mean_t(ARS_t)` (unweighted across the 11 tasks).
   - `wavg = Σ_t (w_t · ARS_t)`, `w_t = task_total_pts_t / Σ task_total_pts_t`
     — **headline ARS_overall**.
4. By length: same mean grouped by `(model, length)` then averaged — for the length
   breakdown / IFS-Length.

## 6. Official leaderboard (paper Table 3 / Table 4 — ARS_overall + IFS)

ARS_overall (Table 3) and IFS(AVG) (Table 4, lower=better). Use these to pick the
alignment baseline.

| Model | ARS_overall | IFS(AVG) |
| --- | --- | --- |
| GPT-4o | **0.758** | 0.079 |
| GPT-4 | 0.738 | 0.107 |
| Qwen2.5-72B-Instruct | 0.706 / 0.707 | 0.102 |
| Llama-3.1-70B-Instruct | 0.694 | 0.147 |
| Qwen2.5-32B-Instruct | 0.650 / 0.651 | 0.124 |
| C4AI-command-r-08-2024 (32B) | 0.626 | 0.143 |
| C4AI-command-r-v01 (35B) | 0.595 / 0.596 | 0.120 |
| Qwen2.5-72B (base) | 0.548 / 0.552 | 0.157 |
| Qwen2.5-14B-Instruct | 0.547 / 0.548 | 0.154 |
| InternLM2.5-7b-chat-1m | 0.523 / 0.533 | 0.143 |
| Qwen2.5-7B-Instruct | 0.519 / 0.520 | 0.168 |
| Llama-3.1-8B-Instruct | 0.491 | 0.158 |
| GLM-4-9b-chat-1m | 0.490 | 0.155 |
| Llama-3.1-70B (base) | 0.422 / 0.433 | 0.257 |
| LWM-Text-Chat-1M (7B) | 0.381 / 0.411 | 0.206 |
| Qwen2.5-32B (base) | 0.394 / 0.396 | 0.332 |
| Qwen2.5-14B (base) | 0.384 / 0.386 | 0.269 |
| Llama-3.1-8B (base) | 0.375 / 0.392 | 0.217 |
| Qwen2.5-7B (base) | 0.213 | 0.391 |
| LWM-Text-1M (7B) | 0.204 / 0.205 | 0.232 |

(Where two numbers appear, Table 3 / Table 4 print slightly different values; both shown.)

## 7. Known non-alignable / caveats

- **Prompt truncation:** the paper right-truncates prompts to each model's context on
  the longest length bucket (models marked † in the paper). Our served endpoint's
  `max-model-len` and its own truncation behaviour will differ from the paper's tokenizer
  truncation — the **120k bucket especially may not be bit-comparable** across serving
  stacks. Expect the largest drift there.
- **Item count 2802 (repo) vs 2766 (paper):** we score the actual shipped 2802 items;
  a per-task-mean → task-weighted-macro aggregation is fairly robust to the ~1.3% count
  delta, but exact parity to the paper number is not expected.
- **IFS:** no committed reusable IFS code upstream; our IFS is computed from paper Eq. 6.
  Treat as secondary until validated against a golden model's IFS column.
- **Greedy decode** (temp 0) removes sampling variance, so single-run ARS is
  deterministic given identical prompts + served model; run-to-run drift comes only from
  the serving stack (truncation, tokenizer, kv-cache numerics).
- **Golden replay** (§2.3) guarantees the *scoring* port is faithful; any gap to the
  leaderboard is therefore attributable to the *candidate generations* (serving/decoding),
  not the scorer.
