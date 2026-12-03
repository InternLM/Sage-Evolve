# LongGenBench (Wu et al., ICLR 2025) — onboarding reference

**Everything here is anchored to the official source.** Any value not traceable
to the upstream repo / paper is flagged as a convention or a derived quantity.

## 1. Identity & source

| Fact | Value | Source |
| --- | --- | --- |
| Benchmark | LongGenBench ("Threading the Needle") | arXiv:2409.02076, ICLR 2025 |
| Authors | Wu et al. | paper |
| Repo | github.com/mozhu621/LongGenBench | — |
| HF | mozhu/LongGenBench | — |
| License | MIT | repo |

> ⚠️ **Name collision.** A *different* benchmark by Liu et al. also calls itself
> "LongGenBench" (github.com/Dominic789654/LongGenBench). This onboarding is the
> **Wu et al. ICLR 2025** one only. Do not mix.

## 2. What it measures

Long-**generation** long-context instruction following. A short prompt (avg
~300–420 words) asks the model to generate a very long, block-structured
document (e.g. a full year of 365 daily entries), where specific "check" events
must appear in the **correct** block. It probes whether a model keeps following
instructions given at the start while generating far into a long output.

> **16K / 32K are output-scale tiers, not input lengths.** Input prompts are
> short; the tier names denote the expected generated length.
> - 16K tier ← `Dataset_short.json` (400 rows; 52 or 100 blocks each)
> - 32K tier ← `Dataset_long.json`  (400 rows; 300 / 361 / 365 blocks each)
> We onboard both as **one combined dataset of 800 rows**.

## 3. Data (SHA-256 pinned)

| File | SHA-256 | rows |
| --- | --- | --- |
| `Dataset/Dataset_short.json` (16K) | `3cf98c4badc330a93d1010f57f6658b09f2ebc2e6428a3df083b652d902d96e8` | 400 |
| `Dataset/Dataset_long.json` (32K)  | `f61048da5ecfb1b717584af8b2dc5999198459e9b95aceedde2dcc6f5cdd35e7` | 400 |

Upstream item fields consumed: `prompt`, `checks_once`, `checks_range`,
`checks_periodic`, `type`, `prefix`, `number`. Types present:
16K = {Week, Floor, Menu Week, Block}; 32K = {Floor, Day, Menu Day, Block}.
Check totals (from the pinned files): 16K once/range/periodic = 1953/1256/2996
(6205); 32K = 2094/2252/3869 (8215). → ~1.4e4 judge calls for the full 800.

Prepared row (`prepare_longgenbench.py`): `id` = `<tier>-<typeSlug>-<idx4>`,
`messages` = `[{"role":"user","content": prompt}]` (NO system message — matches
official inference scripts), `reference` = `""` (no gold text; scoring is
check-based), `metadata` = {tier, type, number, prefix, checks_once/range/periodic}.

## 4. Candidate (tested model) decode config

**Source: official `Evalution/inference_API.py` (open-source / Together path),
verbatim** — this is the path that matches our alignment target (Llama-3.1-8B).

| Param | Value | Note |
| --- | --- | --- |
| max_tokens | **65536** | user-chosen 64×1024; official default is 8000. Enlarged so 32K-tier (up to 365 blocks) is not truncated. |
| temperature | 1 | operator override (inference_API.py used 0.95) |
| top_p | 1 | operator override (inference_API.py used 0.95) |
| top_k | 50 | inference_API.py — ⚠️ **dropped from config**: the framework's OpenAI-chat rollout schema (`validate_endpoint`) rejects it and `chat_payload` never transmits it. Non-alignable. |
| repetition_penalty | 1 | inference_API.py — ⚠️ same: dropped, not transmitted. |
| stop | `["<\|eot_id\|>"]` | inference_API.py — ⚠️ same: dropped, not transmitted. Llama on the API endpoint stops on its own EOS. |
| system message | none | inference_API.py sends only a user message |

> The framework's `/chat/completions` rollout transmits only
> `model/messages/temperature/top_p/max_tokens/seed`. The three Together-only
> knobs above (top_k / repetition_penalty / stop) cannot be expressed on this
> endpoint, so they are omitted from `longgenbench.json` rather than silently
> ignored — see §8.2.

> The alternative `API_Openai.py` (OpenAI path) uses `max_tokens=1600,
> temperature=0.7, seed=6211027, stop=["*** finished"]`. That path is for
> closed-source models and is **not** used here.

## 5. Judge config

**Judge model swapped to `gpt-4o` (Llama channels unavailable on the API endpoint at run time); prompt/verdict logic remain verbatim `Evalution/eval.py`. Decode params temperature/top_p 1, max_tokens 4096 (lowered 2026-09-28 from an earlier 16384 per-operator override; the judge emits ~1 token per check, and 16384 tripped the gpt-4o 4096 completion cap intermittently). See §8 for the judge-drift caveat.**

| Param | Value | Source |
| --- | --- | --- |
| model | `gpt-4o` | operator override (endpoint routes to `gpt-4o-2024-11-20`) — ⚠️ **NOT the paper's judge**; the paper used `meta-llama/Llama-3.3-70B-Instruct` (eval.py). Swapped because all Llama channels return `get_channel_failed` on the API endpoint. Introduces judge-version drift vs Table 3 — see §8. |
| temperature | 1 | operator override (eval.py used 0.95) |
| top_p | 1 | operator override (eval.py used 0.95) |
| max_tokens | 4096 | 2026-09-28 default (eval.py used 50; judge output ~1 token, 4096 avoids the 4096 completion cap 400) |
| seed | 42 | eval.py `SamplingParams` |
| prompt | 3-shot yes/no (embedded + SHA self-check) | eval.py `create_prompts` |
| verdict rule | `'yes' if 'yes' in response.lower() else 'no'` | eval.py `evaluate_accuracy` |

**What the judge sees (getting this wrong mis-scores badly):** for each check,
the 3 few-shot examples + the one block indexed by that check's identifier +
"does it include {event_desc}? yes/no". It never sees the whole generation.

## 6. Scoring pipeline (verbatim ports)

1. **Block split** — `inference.py:process_output`: `(prefix + candidate).split('#*#')`.
   - ⚠️ The separator is **`#*#`** (matches what the prompts instruct and what
     the authoritative vLLM pipeline uses). The stale `API_Openai.py` /
     `API_test.py` `'###'` variant is a dead code path and is NOT used.
   - ⚠️ The **prefix is prepended before splitting** (models often omit the
     leading `#*#` on block 1; without the prefix that block is lost and CR is
     understated). This matches `inference.py:76`.
2. **Block indexing** — `eval.py:parse_blocks`: key each block by the int after
   the type word via regex `rf"{type} (\d+)"` (e.g. "Week 19" → 19). Multi-word
   types ("Menu Week") are passed to the regex verbatim.
3. **Completion Rate (CR)** — `eval.py:calculate_completion_rate`:
   `(expected − missing)/expected × 100`, averaged over items. Rule-based, no judge.
4. **Per-check verdicts** — yes/no judge for every once/range/periodic check
   whose block was generated.

### Metrics

| Metric | Definition | Provenance |
| --- | --- | --- |
| **STIC-1** | mean(acc_once, acc_range, acc_periodic) over present blocks | eval.py `save_accuracy_to_csv` "Average Accuracy", exact — **this is the reported headline** (code-authoritative, zero derivation drift) |
| CR | mean(produced/required × 100) | eval.py, exact — reported alongside STIC-1 as a secondary rule-based signal |
| acc_once / range / periodic | yes-rate over **present** blocks, per type | eval.py `evaluate_accuracy` |
| ~~STIC-2~~ | ~~yes-rate over **all defined** checks (missing block ⇒ wrong)~~ | ⚠️ **NOT emitted.** Derived from the paper text, not the repo CSV (which only emits STIC-1). Dropped so every reported number is code-authoritative. |
| ~~wAvg~~ | ~~CR/100 × STIC-2~~ | ⚠️ **NOT emitted** (paper headline, Table 3). Depends on the paper-derived STIC-2; dropped for the same reason. |

Reported: **STIC-1 (headline) + CR**. Breakdowns emitted: overall, by tier
(16K/32K), by (tier,type).

## 7. Alignment target & official leaderboard

> **Reported metric = STIC-1** (repo "Average Accuracy"). Paper Table 3 prints
> four columns per tier — **CR / STIC-1 / STIC-2 / wAvg** — so the paper's own
> **STIC-1 column** is the alignment basis here, NOT wAvg. The wAvg figures we
> previously tabulated (llama-3.1-8b 16K 20.6% / 32K 14.6%) are the paper's
> *completion-weighted* headline and are **not** what we emit; do not align
> against them.

**Alignment basis (paper Table 3, STIC-1 column):** read the 16K and 32K STIC-1
values for the target row directly from Table 3 when comparing. Our pipeline's
`eval_record.json` reports `metric_name: "STIC-1"` overall and per-tier
(`metric_breakdowns.by_tier[*].stic1`), so the comparison is tier-STIC-1 to
tier-STIC-1.

| Model | 32K STIC-1 in Table 3? | on the API endpoint |
| --- | --- | --- |
| GPT-4o-mini | ✗ (closed-source: no 32K tier) | ✓ gpt-4o-mini |
| GPT-4o | ✗ | ✓ gpt-4o |
| Qwen2-72B | ✓ | maybe |
| **LLama3.1-8B** | **✓ (both tiers)** | ✓ llama-3.1-8b-instruct |
| Mixtral-8x7B | ✓ | maybe |
| LLama3.1-70B | ✓ | ✓ llama-3.1-70b-instruct |

> **Closed-source models (GPT-4o / GPT-4o-mini) have NO 32K score** — the 32K
> tier needs 300–365 blocks, exceeding the OpenAI API output cap at the time, so
> the paper only measured them at 16K. A both-tier alignment requires an
> open-source model. **Alignment target chosen: `llama-3.1-8b-instruct`**
> (both tiers present in Table 3). Compare our per-tier STIC-1 against the
> STIC-1 column of that row; noise from temperature 0.95 ⇒ average `--runs N`.

## 8. Known non-alignable / drift sources

0. **Judge is `gpt-4o`, not the paper's Llama-3.3-70B** — the official judge (`meta-llama/Llama-3.3-70B-Instruct`, eval.py) was unavailable on the API endpoint (`get_channel_failed` on every Llama channel), so the per-check yes/no verdicts are produced by `gpt-4o` (routed to `gpt-4o-2024-11-20`) at temperature/top_p 1, max_tokens 4096. The prompt and verdict rule are still eval.py-verbatim, but a different judge model can shift per-check yes-rates systematically, so **STIC-1 is not strictly comparable to Table 3**; treat the judge-model swap as a fixed, documented drift (cf. the gpt-4o judge caveats in SysBench / DiverseSumm onboarding).
1. **STIC-2 / wAvg not emitted** — the paper's completion-weighted metrics are
   derived from the paper text, not open-sourced in eval.py (§6). We report only
   the code-authoritative STIC-1 (+ CR), so there is **no** STIC-2 derivation
   drift; the trade-off is that our headline is STIC-1, not the paper's wAvg
   headline (align against the paper's STIC-1 column — §7).
2. **top_k / repetition_penalty / `<|eot_id|>` stop** — the framework's
   OpenAI-chat rollout cannot transmit them (schema rejects them; `chat_payload`
   sends only model/messages/temperature/top_p/max_tokens/seed), so they are
   omitted from `longgenbench.json` (§4). The candidate runs with
   temperature/top_p/max_tokens only; this is a fixed, documented gap vs the
   paper's Together decode, not a silent drift.
3. **max_tokens 65536 vs official 8000** — deliberately enlarged so the 32K tier
   is not truncated; this can *raise* CR vs the paper's Together runs, which used
   8000. Any residual CR gap is expected here.
4. **Sampling non-determinism** — temperature 0.95 ⇒ single-run scores are noisy;
   use `--runs N` to average (mean ± pstdev).

## 9. Deliverables

- `scripts/prepare_longgenbench.py` (+ test) — download, SHA-verify, build 800-row snapshot.
- `configs/datasets/longgenbench.json` — input + judge policy (placeholder prompt).
- `scripts/longgenbench_eval.py` (+ test) — official check-based scorer (judge-only).
- `scripts/longgenbench_run.py` — orchestrator (rollout → score, --runs average, auto-redo).
- Shared-file registrations (see onboarding change list): `shared.json`
  allowlist; reject guards in `self_eval.py` / `rerun_judge.py` / `redo_rollout.py`;
  table rows in `SKILL.md` / `dataset-onboarding.md`.
