# Discover Reference

## Scope

Use this reference when the user provides a benchmark or capability target and
Codex must find candidate datasets before downloading them.

## Target Expansion

Classify the target:

| Input type | First action |
|---|---|
| Benchmark name | Look up or create a registry entry before free search. |
| Capability phrase | Expand into task taxonomy, benchmark families, and dataset aliases. |
| Failure slice | Map the observed failure to capabilities and data attributes. |
| Domain/language | Add domain/language filters and translation/multilingual aliases. |

For a benchmark target, generate:

```json
{
  "benchmark": "GSM8K",
  "aliases": ["gsm8k", "grade school math", "math word problems"],
  "canonical_datasets": ["openai/gsm8k"],
  "related_datasets": [],
  "protected_splits": ["test", "validation", "dev"],
  "train_policy": "benchmark_train_requires_explicit_label"
}
```

For a capability target, generate:

```json
{
  "capability": "multi-hop question answering",
  "task_families": ["open-domain QA", "retrieval QA", "supporting-fact QA"],
  "benchmarks": ["HotpotQA", "2WikiMultiHopQA", "MuSiQue"],
  "queries": [
    "multi-hop QA dataset",
    "question answering supporting facts",
    "HotpotQA",
    "retrieval augmented QA dataset"
  ]
}
```

## Search Sources

Use source-specific roles:

| Source | Role | Notes |
|---|---|---|
| Hugging Face | LLM/NLP datasets, parquet/jsonl snapshots | Best download/version UX. Search recall can be weak. |
| GitHub | Original repos, eval scripts, raw files, issue references | Use token for rate limits. Beware unversioned raw URLs. |
| Kaggle | Competition/tabular/domain data | `KAGGLE_API_TOKEN` works with `kagglehub`; search is seed-first unless legacy credentials exist. |
| OpenML | Tabular ML datasets/tasks | Token configured and iris download tested. |
| Zenodo | DOI/research artifact data | Token configured and small file download tested. |
| Figshare | Paper-attached data | Token configured and small file download tested. |
| Dataverse | Academic datasets | Token not configured in this workspace. |
| Semantic Scholar/arXiv/Papers with Code | Discovery of papers, benchmarks, repo links | Use to find sources, not usually direct training data. |

## Helper Script

Use `scripts/discover_datasets.py` for a first-pass candidate list:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python .agents/skills/new-data-public-ingestion/scripts/discover_datasets.py \
  --target GSM8K \
  --out-dir discovery_trials/gsm8k
```

It writes `query_plan.json`, `candidates.json`, and
`ranked_candidates.json`. It currently searches Hugging Face, GitHub, Zenodo,
Figshare, OpenML, and Kaggle.

Use `--sources` to avoid slow or irrelevant platforms:

```bash
python .agents/skills/new-data-public-ingestion/scripts/discover_datasets.py \
  --target "multi-hop QA" \
  --sources huggingface github zenodo figshare \
  --out-dir discovery_trials/multihop_qa_core_sources
```

The helper also writes `target_spec.json`. Pass policy flags when the default
policy is too conservative or too broad:

```bash
python .agents/skills/new-data-public-ingestion/scripts/discover_datasets.py \
  --target GSM8K \
  --target-type benchmark \
  --benchmark-train review \
  --protected-splits test validation dev \
  --license-allowlist mit apache-2.0 cc-by-4.0 \
  --max-download-bytes 500000000 \
  --out-dir discovery_trials/gsm8k
```

Use `scripts/target_spec.py` only when the target policy must be captured
before discovery or shared across multiple discovery/download runs. For a
single run, `discover_datasets.py` already writes `target_spec.json`.

## Candidate Scoring

Score every candidate with explicit evidence and separate triage fields:

```json
{
  "dataset_id": "openai/gsm8k",
  "source": "huggingface",
  "score": 8.2,
  "score_components": {
    "relevance": 6.3,
    "provenance": 1.0,
    "downloadability": 0.9,
    "license": 0.0,
    "contamination_risk": -1.0,
    "popularity": 1.0,
    "recency": 0.8
  },
  "reject_reasons": [],
  "review_reasons": ["license_unknown", "benchmark_family_overlap"],
  "license": "mit",
  "gated": false,
  "size_estimate_bytes": 2725633,
  "evidence_urls": ["https://huggingface.co/datasets/openai/gsm8k"]
}
```

Recommended dimensions:

- Name/alias match.
- README/card match to target capability.
- Official or paper-linked provenance.
- Publication date, actual data-update date, and maintenance recency.
- License and gated/private status.
- Available train/dev/test splits.
- Estimated size and file format.
- Whether rows have usable input/output fields.
- Benchmark leakage risk.

The current script implements lightweight triage scoring. It does not prove
license compatibility, train permission, split availability, or low
contamination risk; use preview, manifest review, and contamination checks
before training.

## Select Candidates For Download

Search ranking is only a recall and triage aid. Do not choose a download from
names, README text, popularity, or the aggregate discovery score alone. Before
a full download, inspect representative records and write
`candidate_selection_review.json` with evidence for what was selected and
rejected.

Derive a target profile from the benchmark specification, scoring contract,
item samples, item-level evaluation failures, and the existing training-data
inventory. Keep the profile task-appropriate rather than imposing a fixed set
of fields across unrelated benchmarks. It must be detailed enough to identify:

- What a successful example requires the model to do, rather than only the
  benchmark's topic or name.
- Which observed failure slices or missing capabilities the acquisition should
  address.
- Which dataset properties materially affect transfer to the target.
- What constitutes a usable input, target answer, and optional trajectory.
- Which capabilities and data regions are already well covered by the current
  corpus and therefore have lower marginal value.

Search and review candidates through multiple routes:

1. The canonical benchmark dataset and any train-eligible split.
2. Related benchmarks with independent examples and the same required
   capability or task contract.
3. Non-benchmark datasets whose examples exercise the same capability even if
   their surface domain or format differs.
4. Data that covers a specific failed component when no end-to-end dataset is
   available.

The benchmark itself is allowed to be downloaded. Download permission and
training permission are separate decisions: protected evaluation items may be
downloaded for inspection, profiling, or reproducible evaluation while still
being excluded from training. A benchmark's train split may be selected for
training when its license and the declared training policy allow it.

For each candidate, base the decision on sample evidence and record:

- `target_fit`: how the examples exercise the target capability and task
  contract.
- `failure_slice_coverage`: which observed weaknesses the data can address.
- `marginal_coverage`: what it adds beyond data already admitted to the corpus.
- `sample_evidence`: inspected record identifiers and concise findings.
- `label_usability`: whether inputs and expected outputs are trustworthy.
- `trajectory_status`: usable, missing, weak, or not applicable.
- `upgradeable`: whether train-eligible records with missing or weak responses
  can be filtered or reviewed after materialization.
- `contamination_disposition`: clear, protected original item found, or review,
  with matched record evidence.
- `selected_scope`: exact configs, splits, files, and any subset filters to
  download.
- `decision`: select, review, or reject, with reasons.

Prefer a complementary portfolio that covers the target gaps over blindly
downloading the highest-ranked single dataset or an entire repository. Select
only the configs, splits, and files supported by the review. Missing or weak
trajectories are not by themselves a reason to reject relevant data when the
underlying task and answer supervision are trustworthy and the records can be
upgraded later.

### Contamination Boundary

Capability, domain, format, or difficulty similarity is not contamination.
Highly similar independent questions are valid candidates and should not be
rejected merely because an embedding, n-gram, or heuristic similarity score is
high.

Treat a record as contamination when it is a protected benchmark original item
or the same underlying item copied through a mirror, reformat, translation, or
another answer-preserving transformation. Use exact matching and similarity
retrieval to find records for review, then determine whether they share the
same underlying item. A similarity threshold alone must not automatically
reject an otherwise independent example.

If protected originals occur inside an otherwise useful dataset, exclude those
records and retain the clean remainder when licensing and policy allow it.
Preserve matched identities and the decision evidence in the selection review
and later contamination report.

Suggested envelope:

```json
{
  "target": "target benchmark or capability",
  "target_profile_evidence": ["benchmark specification", "item-level failures"],
  "existing_corpus_reviewed": true,
  "candidates": [
    {
      "dataset_id": "publisher/dataset",
      "target_fit": ["evidence-backed capability overlap"],
      "failure_slice_coverage": ["observed failure slice"],
      "marginal_coverage": "adds examples not covered by the current corpus",
      "sample_evidence": ["config/split/row-id"],
      "label_usability": "usable",
      "trajectory_status": "missing",
      "upgradeable": true,
      "contamination_disposition": "clear",
      "selected_scope": {"configs": ["default"], "splits": ["train"]},
      "decision": "select",
      "decision_reasons": ["directly covers the diagnosed gap"]
    }
  ]
}
```

### Recency policy

Use `--recency-as-of YYYY-MM-DD` so rankings are reproducible. The discovery
script assigns a small recency component and records `recency_evidence` with
the source field, normalized timestamp, evidence type, age, and as-of date.

Prefer dates in this order:

1. Actual data/content update.
2. Dataset publication or upload.
3. Repository maintenance, which receives reduced weight because a README or
   metadata edit does not prove that the data changed.

When relevance, quality, provenance, license, and contamination risk are
otherwise comparable, prefer the newer dataset. Do not promote an irrelevant,
poorly labeled, unlicensed, or contaminated source merely because it is new.
Treat missing or ambiguous dates as a review reason, not proof that a dataset
is old.

## Search Pitfalls

- Hugging Face dataset search with natural-language queries can miss canonical
  datasets. Use exact repo seeds and multiple aliases for common benchmarks.
- Search should use multiple query variants and cross-source evidence.

## Minimal Benchmark Registry Seeds

Start with:

| Benchmark | Canonical / common dataset |
|---|---|
| GSM8K | `openai/gsm8k` |
| MMLU | `cais/mmlu` |
| MBPP | `Muennighoff/mbpp` or verified maintained mirrors |
| HotpotQA | `hotpotqa/hotpot_qa` |
| ARC | `allenai/ai2_arc` |
| HellaSwag | `Rowan/hellaswag` or maintained mirrors |
| TruthfulQA | `truthfulqa/truthful_qa` |
| HumanEval | `openai/openai_humaneval` or benchmark harness source |

Verify repo ids at runtime; datasets move, mirror, or deprecate.
