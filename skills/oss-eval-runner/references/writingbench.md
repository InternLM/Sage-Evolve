# WritingBench

WritingBench (Wu et al., 2025, arXiv:2503.05244; https://github.com/X-PLUG/WritingBench,
Apache-2.0) is a generative-writing benchmark of 1,000 queries (445 zh / 555 en)
across six primary domains and ~100 subdomains. Each query ships with exactly
five **instance-specific** evaluation criteria in its `checklist`; every criterion
has a `name`, a `criteria_description`, and explicit scoring bands for the five
tiers `1-2`, `3-4`, `5-6`, `7-8`, `9-10`.

## Scoring (official, criteria-aware)

The runner uses `evaluation_method: "writingbench"` and mirrors the official
`evaluate_benchmark.py`:

- **One judge call per criterion** (five calls per query, `EVAL_TIMES=1`). The
  prompt is the verbatim `evaluate_prompt` from the repository's `prompt.py`; the
  `{criteria}` placeholder is filled with **one full criterion object at a time**
  (matching the official `criteria=c` interpolation, i.e. `str(dict)`), alongside
  the query and the candidate response.
- Each call must return `{"score": <int 1-10>, "reason": <str>}`; retried up to 3×.
- **Per-query score** = mean of the five criterion scores (reported on the native
  1–10 scale as `metric_score`, the leaderboard's 0–100 view is `metric_score × 10`).
- The runner also stores a 0–1 normalized `score = (mean − 1) / 9` and derives
  `passed` from `pass_threshold` for the shared coverage/pass-rate accounting.
- Reasoning-model outputs are truncated at the official `</think>\n\n` marker
  before scoring.

Judge sampling matches the paper's `ClaudeAgent`: `temperature=1.0`, `top_p=0.95`,
`max_tokens=2048`. Response generation defaults follow the repo:
`temperature=0.7`, `top_p=0.8`, `max_tokens=16000`. `metric_breakdowns` groups the
per-query scores by `domain1`, `domain2`, and `lang`.

**Judge model:** GPT-4o (confirmed with the user). The paper's own judge is
Claude-3.7-Sonnet; the live leaderboard has since moved to Claude-Sonnet-4.5. A
released fine-tuned critic (`AQuarterMile/WritingBench-Critic-Model-Qwen-7B`) is
an alternative not wired here. Reported paper headline scores (1–10 overall):
Claude-3.7 7.85, Qwen-Max 7.16, GPT-4o 6.81, Deepseek-R1 7.70.

## Prepared input

`scripts/prepare_writingbench.py` downloads the official
`benchmark_query/benchmark_all.jsonl` (pinned at commit
`ae2d5176449b7b769815482641d35926f26793eb`), validates that every row has an
integer `index`, non-empty `query`/`domain1`/`domain2`, `lang ∈ {zh, en}`, and
exactly five well-formed criteria, then writes an immutable snapshot plus a
SHA-256 manifest. Each prepared row is
`{"id": <index>, "prompt": <query>, "metadata": {index, domain1, domain2, lang, checklist}}`.
WritingBench ships no ground-truth answer, so no `reference` is emitted.

```bash
python skills/oss-eval-runner/scripts/prepare_writingbench.py \
  --download \
  --source-file ./datasets/WritingBench/source/benchmark_all.jsonl \
  --output ./datasets/WritingBench/prepared/writingbench.jsonl
```
