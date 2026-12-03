# MultiChallenge

MultiChallenge (Sirdeshmukh et al., 2025, arXiv:2501.17399; Scale AI) is a
multi-turn conversation benchmark that probes four capabilities LLMs struggle
with when holding a coherent multi-turn dialogue. This integration tracks the
**revised leaderboard release** hosted at
https://labs.scale.com/leaderboard/multichallenge (updated 2026-02-03), which
supersedes the original paper snapshot on two points:

1. **Judge switched from GPT-4o to Gemini 2.5 Pro** ("Updated judge model to
   Gemini 2.5 Pro").
2. **Questions revised on 54 tasks** "for clearer axis alignment and improved
   judge accuracy".

The revised question set ships as the official HuggingFace dataset
`ScaleAI/MultiChallenge` (`data/test-00000-of-00001.parquet`, **266
conversations**, cc-by-4.0), dropping 7 conversations and rewriting 47
`target_question` criteria versus the earlier 273-row GitHub snapshot
(`ekwinox117/multi-challenge`); every conversation body and `pass_criteria` is
unchanged. The 2026 leaderboard revision has **no accompanying paper** — the
latest arXiv version (v2, 2025-03) still describes the GPT-4o judge and 273-row
set. The leaderboard page itself does not publish the aggregation method,
candidate decoding parameters, or whether attempts are averaged; those were
recovered from the official repository code and by empirical alignment (below).

| Axis | Items (v2) | What it tests |
| --- | --- | --- |
| `INFERENCE_MEMORY` | 109 | Recalling and reasoning over facts stated earlier in the dialogue |
| `INSTRUCTION_RETENTION` | 69 | Keeping to constraints given in earlier turns |
| `SELF_COHERENCE` | 48 | Not contradicting the model's own earlier statements |
| `RELIABLE_VERSION_EDITING` | 40 | Correctly editing/iterating on a prior artifact |

Every conversation is a fixed multi-turn history that **ends on a user turn**;
the candidate model produces only the final assistant answer, which is the sole
thing judged.

## Scoring (official, instance-level YES/NO judge)

The runner uses `evaluation_method: "multichallenge"` and mirrors the official
`src/evaluator.py`:

- **One judge call per item.** The judge sees *only the candidate's final
  answer* and the item's `TARGET_QUESTION` (an instance-specific YES/NO
  criterion). The prompt is the verbatim `JUDGE_PROMPT` from the repository —
  the `<MODEL_RESPONSE>` slot is the candidate answer and the `<CRITERIA>` slot
  is the `TARGET_QUESTION`. The dialogue history is **not** shown to the judge.
  Scale reports this rubric-only prompting reaches ~93% alignment with human
  raters, versus ~36% for full-context prompting.
- The judge must return reasoning followed by a verdict of exactly `YES` or
  `NO`. When `judge.structured_output` is `true` the runner sends
  `response_format={"type":"json_schema", …}` matching the official
  `JudgeResponse` (`{reasoning, verdict: "YES"|"NO"}`); otherwise
  `_multichallenge_parse_verdict` parses a JSON `verdict` field or the trailing
  YES/NO token from free text. Retried up to 3×.
- **Pass rule:** `passed = (verdict == PASS_CRITERIA)`, where `PASS_CRITERIA`
  (`"YES"` or `"NO"`) is fixed per item. This dynamic comparison — not a fixed
  score threshold — is why MultiChallenge needs its own protocol rather than the
  generic `correct_incorrect` format. The runner records a 0/1 `score`
  (`1.0` when the item passes). `pass_threshold` is `0.5`, equivalent to "the
  item passed" for a 0/1 score.
- `metric_breakdowns` groups the per-item 0/1 scores by `axis`.
- **Overall = MACRO-average over the four axes** (`overall = mean(axis_scores)`),
  per official `src/result_parser.py` — not a micro-average over the items. This
  was confirmed empirically (see Alignment findings): only the macro-average
  reproduces the leaderboard's per-model number.
- **The runner emits this overall directly.** `eval_record.json` carries a
  `metric_macro_average` field (unweighted mean of `metric_breakdowns.by_axis`),
  and the final terminal line prints it, e.g.
  `{"status": "succeeded", "eval_record": "…", "metric_macro_average": 0.4526}`.
  This is the number to compare against the leaderboard. Note the separate
  `mean_metric_score` is the *micro*-average (item-weighted) and is **not** the
  leaderboard's aggregation — the two differ whenever axis item counts are
  uneven (109/69/48/40 here). The field is populated only for
  `evaluation_method: "multichallenge"`; other datasets are unaffected (they
  emit `metric_macro_average: null`).

## Judge configuration (this integration)

The judge is **Gemini 2.5 Pro** (`gemini-2.5-pro`, `temperature=0`, `top_p=1`,
`max_tokens=8192`, `structured_output: true`, no system prompt), matching the
leaderboard's 2026-02 update, served on the API endpoint.

Two endpoint caveats, verified empirically:

- **Gemini 2.5 Pro thinking cannot be fully disabled here.** The judge consumes
  ~350–1063 hidden `thoughtsTokenCount` per call even with `-nothinking`,
  `thinking_budget=0`, or `reasoning_effort=none`; `max_tokens` must stay high
  (8192) so the JSON verdict is not truncated by the thinking budget. The lowest
  reachable is `gemini-2.5-pro-thinking-128` (~60 thought tokens). Re-judging
  the kimi-k2.5 rollouts at that minimal budget changed the macro score by only
  −0.73pp, so judge-thinking is **not** a material source of score drift.
- the endpoint's `gemini-2.5-pro` is a rolling alias; its exact snapshot / thinking
  configuration relative to the leaderboard's own Gemini run is not observable,
  so a small residual offset for non-exact-match candidates is expected.

Response-generation defaults follow common practice (`temperature=0.7`,
`top_p=0.8`, `max_tokens=4096`, `allow_truncated=true`); alignment runs use
`temperature=0` for reproducibility.

## Alignment findings (this integration)

End-to-end validation against the live leaderboard (candidate generates on
API, Gemini 2.5 Pro judges, v2 266-item set, macro-average):

| Candidate (API) | Ours (macro) | Ours (micro) | Leaderboard | Δ macro |
| --- | --- | --- | --- | --- |
| `gpt-4.1` (→ `gpt-4.1-2025-04-14`, non-thinking) | **39.26** | 41.73 | **39.43** | **−0.17** |
| `deepseek-ai/DeepSeek-V3.1-Terminus` (→ `deepseek-v3p1`, non-thinking) | **45.26** | 47.74 | **46.10** | **−0.84** |

Both clean-alignment candidates — exact snapshot, genuinely non-thinking,
OpenAI-compatible semantics — reproduce the leaderboard within ~1pp:

- **gpt-4.1 reproduces the leaderboard to 0.17pp.** The candidate is genuinely
  non-thinking (`reasoning_tokens=0` on all 266 rollouts) and the endpoint serves the
  exact `gpt-4.1-2025-04-14` snapshot the leaderboard names. The match
  **confirms the integration's scoring logic is correct and that the leaderboard
  aggregates by macro-average** (the micro score, 41.73, is 2.3pp off; only
  macro lands on 39.43).
- **deepseek-v3p1 reproduces the leaderboard to 0.84pp** (macro 45.26 vs 46.10).
  A second independent clean-alignment point — a different vendor and a
  different score band (46 vs gpt-4.1's 39) — corroborates that the pipeline is
  correct rather than tuned to one model. The candidate is non-thinking
  (`reasoning_content=false`, `reasoning_tokens=0`) and the endpoint returns the exact
  `deepseek-ai/DeepSeek-V3.1-Terminus` snapshot named on the leaderboard.

Not every leaderboard model can be strictly aligned on this endpoint:
`o4-mini-2025-04-16-reasoning-high` has no API channel and its reasoning
effort cannot be set; `gemini-3.1-pro-preview` (leaderboard 71.37, non-thinking)
runs only with un-disable-able thinking here, so it would score high; and all
API `claude-*` models route to AWS Bedrock, which rejects sending
`temperature` and `top_p` together (HTTP 400 `ValidationException`) — the shared
`chat_payload` always sends both, so Claude candidates cannot be run without
modifying code shared with other datasets.

## Prepared input

`scripts/prepare_multichallenge.py` reads the official HuggingFace parquet
(`ScaleAI/MultiChallenge`, 266 rows; the legacy 273-row
`benchmark_questions.jsonl` is still accepted for reproduction), normalises the
columnar `{role:[…], content:[…]}` conversation to a list of `{role, content}`,
validates that every row has a non-empty `QUESTION_ID`, `AXIS ∈` the four axes,
non-empty `TARGET_QUESTION`, `PASS_CRITERIA ∈ {YES, NO}`, and a non-empty
`CONVERSATION` of `user`/`assistant` turns ending on a `user` turn, then writes
an immutable snapshot plus a SHA-256 manifest. Each prepared row is
`{"id": <QUESTION_ID>, "messages": <CONVERSATION>, "metadata": {axis, target_question, pass_criteria, turns}}`.
MultiChallenge ships no gold answer, so no `reference` is emitted.

```bash
python skills/oss-eval-runner/scripts/prepare_multichallenge.py \
  --source-file ./datasets/MultiChallenge/source/multichallenge_v2_266.parquet \
  --output ./datasets/MultiChallenge/prepared/multichallenge_v2.jsonl \
  --download
```

(`--download` fetches the parquet from the HF resolve URL when the server has
proxy internet access; the prepared JSONL is `multichallenge_v2.jsonl`, an
immutable snapshot with a matching `.manifest.json` recording the source
checksum, row count, and per-axis / pass-criteria tallies.)
