# AA-LCR

The runner consumes a preassembled `AA-LCR_eval.jsonl`. The dataset config
extracts the short question between the official `START QUESTION` and
`END QUESTION` markers, so document context is sent only to rollout and never
to the judge.

To build the JSONL from the official CSV and document archive:

```bash
python scripts/prepare_aa_lcr.py \
  --dataset-dir /absolute/path/AA-LCR \
  --output /absolute/path/AA-LCR/AA-LCR_eval.jsonl
```

The source directory must contain `AA-LCR_Dataset.csv` and
`extracted_text/AA-LCR_extracted-text.zip`. The adapter validates required
columns, unique IDs, safe archive paths, referenced documents, UTF-8 text, and
token counts, then records source and output SHA-256 values.

The exact dataset ID is `AA-LCR`. The configured judge uses
`input_mode=prompt_answer_reference`, `response_format=correct_incorrect`, and
threshold `1.0`; only `CORRECT` maps to a passing score.

The bundled profile is a reproducible local judge setup and is not a current
Artificial Analysis leaderboard reproduction. See the official scoring policy:
<https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/blob/main/README.md#scoring-approach>.

AA-LCR prompts can average about 100k input tokens. Confirm the rollout context
window and request-size limits before a full run. A sampled run is not a full
100-question benchmark result.
