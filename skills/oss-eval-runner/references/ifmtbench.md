# IFMTBench

IFMTBench is Tencent's multilingual translation instruction-following benchmark.
The official release contains single-constraint and multi-constraint JSONL files.
Each row uses `md5` as the identifier, `input` as the full translation prompt,
`output` as the reference translation, and `class` to describe constraint types.
Optional fields carry glossary, style, background, layout, structured-data, and
code/tag metadata.

Official sources:

- <https://github.com/Tencent-Hunyuan/Hy-MT2/tree/main/IFMTBench>
- <https://arxiv.org/abs/2605.28218>

Prepare one immutable input snapshot by combining the official splits:

```bash
python skills/oss-eval-runner/scripts/prepare_ifmtbench.py \
  --input /path/test_single_constraint.jsonl /path/test_multi_constraint.jsonl \
  --output ./datasets/IFMTBench/prepared/ifmtbench.jsonl
```

The adapter preserves every official field, adds `_runner_id` from the official
`(md5, instruction_lang)` identity, rejects duplicate pairs, refuses to
overwrite output, and prints the output SHA-256. The original `md5` remains in
each row for compatibility with official response files. The dataset config
maps `_runner_id`, `input`, and `output` to the runner item/prompt/reference
fields, requires the always-present `class` and `origin_text` fields, and
preserves optional constraint-specific fields such as `meta_data`, `term_dict`,
and `data_format` through `metadata_optional_fields`.

The runner implements the official scoring policy: deterministic layout,
structured-data, code/tag, and glossary checks; the official glossary fallback
and style/background prompts; and
`final_score = gate_score × average(continuous_scores)`. Scoring dispatches on
the dataset's Chinese `class` labels (`机器翻译-布局保留翻译` → layout gate,
`机器翻译-结构化数据翻译` → structured gate, `机器翻译-代码标签保留翻译`/`机器翻译-内联代码保留翻译`
→ code/tag gate, `机器翻译-术语表约束翻译` → glossary gate, `机器翻译-风格指令遵循`
→ style continuous, `机器翻译-带上下文背景翻译` → background continuous); rows are
frequently multi-class. A successful IFMTBench
judge record reports the normalized score and its 0–100 `metric_score` under
`IFMTBench-IF_Score`. The judge calls use the configured OpenAI-compatible
endpoint with the official defaults (`temperature=0`, `top_p=0.6`,
`max_tokens=8192`). Do not raise the judge `max_tokens` above the endpoint's
completion cap; the official policy is 8192.

The exact dataset ID is `IFMTBench`; it is already included in
`shared.json.enabled_datasets`. Run the standard dry-run and full evaluation
commands from `SKILL.md` with `configs/datasets/ifmtbench.json`.
