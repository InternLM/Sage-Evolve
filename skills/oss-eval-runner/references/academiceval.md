# AcademicEval

AcademicEval is a live long-context academic-writing benchmark built from arXiv
papers. The bundled profile covers all four official base test settings:
`title_10K`, `abs_9K`, `intro_8K`, and `related_34K` (1519 rows in the pinned
release). The longer random-demonstration and co-author-graph settings are
controlled variants of the same target papers and are not mixed into this
default score.

Official sources:

- <https://huggingface.co/datasets/ulab-ai/AcademicEval>
- <https://github.com/ulab-uiuc/AcademicEval>
- <https://arxiv.org/abs/2510.17725>

The data is CC-BY-4.0. The preparation script pins Hugging Face revision
`7d69a2f4fd8abd15bb858917a9d7a7e9e4f92da4`, downloads the official test lists
and source JSON files, validates their shape, recreates the official non-RAG
prompts, and records every source SHA-256 in a sidecar manifest:

```bash
python skills/oss-eval-runner/scripts/prepare_academiceval.py \
  --source-dir ./datasets/AcademicEval/raw \
  --output ./datasets/AcademicEval/prepared/academiceval.jsonl \
  --download
```

The script refuses to overwrite either the prepared JSONL or its
`academiceval.manifest.json` provenance record. Each prepared row contains a
unique `setting:arxiv_id` ID, the rendered rollout `prompt`, the paper section
as `reference`, task/setting metadata, the source URL, and the source-file
digest. Prompts are not silently truncated; use a rollout model whose context
window covers the selected setting.

The paper reports BERTScore and ROUGE-L and also specifies a pairwise
LLM-as-a-Judge evaluation over Novelty, Feasibility, Consistency, Factuality,
and Academic Style. This runner uses that pairwise rubric: Answer 1 is the
original paper text and Answer 2 is the candidate. A candidate win has score
1, and `eval_record.json` reports the mean as
`AcademicEval-LLM-Judge-Win` on a 0–100 scale, plus breakdowns by task and
setting. The checked-in `gpt-4o` judge is an operational substitute for the
paper's Mixtral-8x22B judge, so results are not directly comparable with the
paper unless the judge model is changed to the same checkpoint.

Run the standard dry-run first:

```bash
python skills/oss-eval-runner/scripts/self_eval.py \
  --config skills/oss-eval-runner/configs/shared.json \
  --dataset-config skills/oss-eval-runner/configs/datasets/academiceval.json \
  --rollout-config skills/oss-eval-runner/configs/rollout.json \
  --output-dir /absolute/path/eval_runs/academiceval/run_001 \
  --dry-run
```

A sampled run is not a full four-setting result. Report the overall win rate
only when coverage is 1.0, and retain the per-setting breakdown because output
length and abstraction differ substantially across the four tasks.
