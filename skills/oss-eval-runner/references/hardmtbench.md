# HardMTBench

HardMTBench is a bidirectional Chinese-English translation benchmark with
20,000 directional items across 12 knowledge-intensive domains. The official
release is a JSONL file whose core fields are `id`, `source_text`, `reference`,
`source_language`, and `target_language`.

The runner consumes the official JSONL directly. Copy
`configs/datasets/hardmtbench.json` to an iteration-owned path and set
`input` to the downloaded `HardMTBench.jsonl`. No data conversion is required.
The configured rollout template asks for only the translation and uses the row's
source and target languages. Top-level annotations are retained in artifact
metadata through `metadata_fields`.

The dataset config selects reference-based GEMBA direct assessment. The judge
receives the source, human reference, and candidate translation and returns one
integer in `[0, 100]`. `judgments.jsonl` stores both `metric_score` on the
official scale and normalized `score`; `eval_record.json` reports
`mean_metric_score` plus per-direction and per-domain breakdowns. A pass
threshold is intentionally absent because GEMBA-DA is a continuous quality
metric.

The HardMTBench paper evaluates with `gpt-oss-120b` as the GEMBA judge. The
example instead uses the configured OpenAI-compatible `gpt-4` judge endpoint.
All endpoints use the shared `shared_eval` credential from `configs/secrets.json`. To
reproduce the paper's judge choice, point
`judge.api_base` at a compatible service and set `judge.model` to
`gpt-oss-120b` in the dataset config.

The paper also reports xCOMET-XXL and terminology surface accuracy as
complementary diagnostics. Those are not interchangeable with GEMBA-DA; this
OpenAI-compatible model-judge runner currently reports the GEMBA-DA component.

Official sources:

- <https://github.com/jasonNLP/HardMTBench>
- <https://arxiv.org/abs/2605.28315>
- <https://github.com/MicrosoftTranslator/GEMBA>
