# SummHay (Summary of a Haystack) 接入说明

> 本文件锚定 SummHay 接入 oss-eval-runner 的**全部事实源**（逐条可核查），并说明字段、
> 评分、聚合与已知不可对齐项。动手前的事实锚定见 benchmark-onboard §3。

## 概览

- **全称**：Summary of a Haystack（SummHay），Salesforce。
- **论文**：arXiv:2407.01370, *"Summary of a Haystack: A Challenge to Long-Context LLMs and RAG Systems"*。
- **仓库**：`https://github.com/salesforce/summary-of-a-haystack`，**pin commit
  `837ce0a96d05fd21ea3360c44d83d39fa743c70a`**，License **Apache-2.0**。
- **任务**：长上下文多文档摘要。给 ~100 篇同主题文档（对话或新闻）+ 一个 subtopic query，
  模型产出**带引用标记 `[k]` 的 bullet-point 摘要**（官方 prompt 要求 ≤ 300 词、每条 bullet
  给出所引文档编号）。
- **本次接入设定**：**仅 Full 长上下文设定**（不接 retrieval 变体）；**1 个 item =
  1 个 (topic, subtopic) 摘要任务**。

## 解码配置（本接入口径，统一默认矩阵）

- **待测 rollout**：`max_tokens = 65536`、`temperature = 1`、`top_p = 1`、`timeout_seconds = 1200`、`max_workers = 32`。
- **LLM judge（gpt-4o）**：`max_tokens = 4096`、`temperature = 0`、`top_p = 1`、`max_workers = 32`。
- 依 benchmark-onboard §7.3 统一默认矩阵：除非原论文 / 官方 github 源码 / 官方榜单对某项解码参数有明确硬性规定，rollout 的 `max_tokens` 默认 `65536`、judge 的 `max_tokens` 默认 `4096`（实测 judge 输出普遍 &lt; 数百 token，16384 只会触发 上游 API  gpt-4o 4096 completion cap 的间歇 HTTP 400）。本 bench 官方未硬性规定输出长度，故采用默认。

## 事实源锚定表（全部逐字来自 pin commit）

| 事实 | 出处（commit `837ce0a`） | 值 |
| --- | --- | --- |
| 候选 prompt（对话） | `prompts/summarization_conv.txt` | SHA `40edcab6…9fb2c`，逐字填充 |
| 候选 prompt（新闻） | `prompts/summarization_news.txt` | SHA `ebc949c5…a92b18`，逐字填充 |
| judge prompt | `prompts/eval_summhay.txt` | SHA `5363d87f…5aae25`，逐字填充 `[[INSIGHT]]`/`[[BULLETS]]` |
| judge 模型 | `populate_eval.py` 默认 `--evaluator_model_card` | **gpt-4o** |
| judge 调用形态 | `populate_eval.evaluate_insights` | **单条 user message**，无 system prompt；逐 insight 一次调用 |
| bullet 切分 | `populate_summaries.bullet_processor` | `summary.split("\n")` → strip → 去空 |
| Coverage 打分 | `utils_eval.compute_single_sample_scores` | FULL=1.0 / PARTIAL=**0.5** / NO=0 |
| Citation 打分 | 同上 | 命中 bullet 的 `[k]` 集合 vs gold ref 文档集合，算 **P/R/F1** |
| Joint | 同上 | 逐 insight = coverage × citation(F1) |
| cite_offset | 同上函数签名注释 | 模型 eval = **0**（=1 仅用于人工标注者） |
| 引用编号对齐 | `utils_eval.build_ref_insight2docids` | gold 文档号 = `enumerate(documents)` 的 `i+1`（documents 原序） |
| 聚合口径 | `utils_eval.compute_2d_rag_results(skip_mean=True)` + `np.mean` | 把所有 subtopic 的**逐 insight 分数摊平进一个列表再求均值**（micro over insights） |
| 数据文件 | `data/topic_{conv,news}{1..5}.json` | 10 topic |
| item 数 | 逐文件实测 | **92**：conv 5×10=50，news 9+9+9+8+7=42 |
| full-ctxt 输入长度 | 实测 cl100k | 每题约 100 篇文档，~数十万字符 |

## 引用编号对齐（关键，已验证）

`build_ref_insight2docids` 用 `enumerate(topic["documents"])` 的位置 `i+1` 作为某 insight 的
gold 参考文档号；候选 prompt 里文档也按**原序** `Conversation/Article i+1` 编号
（`prepare_summhay.build_conv_prompt`/`build_news_prompt`），因此候选写出的 `[k]` 与 gold 文档号
在同一编号系里。已对全部 1000 篇文档核验 `idx == 位置`，对齐无偏。

## conv vs news 的 `[N_insights]` 差异（易错点）

- **conv**：`[N_insights]` = 该 subtopic 的 insight 数（`len(subtopic["insights"])`）。
- **news**：`[N_insights]` = **被至少一篇文档讨论到的** insight 数
  （`populate_summaries.get_insights_discussed`），可能小于 subtopic insight 总数。

`prepare_summhay.py` 已按两分支各自实现，勿混用。

## 交付物（全部新增文件）

| 文件 | 作用 |
| --- | --- |
| `scripts/prepare_summhay.py` | git clone（走代理）pin commit → 校验每个消费文件 SHA → 逐 (topic,subtopic) 产 prepared JSONL + manifest；拒绝覆盖 |
| `scripts/test_prepare_summhay.py` | 离线合成 topic 测：prompt 填充、引用对齐、conv/news 分支、拒绝覆盖 |
| `configs/datasets/summhay.json` | 照 discox.json 结构；judge 块为占位（真实 prompt 由专属脚本从校验过的官方源构建） |
| `scripts/summhay_eval.py` | 专属评分脚本：逐 insight gpt-4o coverage + 确定性 citation-F1 + 官方聚合；产 run_manifest/judgments/eval_record |
| `scripts/test_summhay_eval.py` | 离线测：与 `compute_single_sample_scores` 对拍、官方 3 例、聚合、prompt 校验、verdict 解析 |
| `references/summhay.md` | 本文件 |

## prepared 行格式

```json
{
  "id": "topic_conv1__s1",
  "prompt": "<官方 summarization_{conv|news}.txt 逐字填充的完整候选输入>",
  "reference": ["insight one text", "insight two text"],
  "metadata": {
    "domain": "conversation" | "news",
    "topic_id": "...", "subtopic_id": "...",
    "insights": [{"insight_id": "...", "insight": "..."}],
    "insight_ref_citations": {"i1": [1, 3], "i2": [2]},
    "n_docs": 100
  }
}
```

打分所需 ground truth（gold insights + 每 insight 的 gold 引用文档号）全部内嵌 metadata，
`summhay_eval.py` 不再依赖原始 topic 文件。

## 两阶段运行

1. **候选生成**（通用）：`self_eval.py` 用 `configs/datasets/summhay.json` + `rollout.json`
   跑 rollout → 产 `rollouts.jsonl`（长上下文，`timeout_seconds` 给足）。
2. **评分**（专属）：`summhay_eval.py --config shared.json --dataset-config summhay.json
   --rollouts <rollouts.jsonl> --output-dir <out>`。逐 insight 调 gpt-4o（官方
   eval_summhay.txt，SHA 校验）→ 复算 coverage/citation-F1/joint → 官方摊平聚合。
   `status=="succeeded"` 要求每个被选 item 的每个 insight 都判成功（`coverage==1.0`）。

## 已知不可对齐 / 风险项

- **gpt-4o 版本漂移**：官方用当时的 gpt-4o；API channel 上的 gpt-4o 快照可能不同 →
  coverage 判定会有小幅漂移。
- **retrieval 设定未接入**：论文 Table 里 full-ctxt 与多种 retriever 列，本次只接 full-ctxt。
- **候选解码参数**：论文未逐一公布每个候选的 temperature/top_p；本框架统一用
  `temperature=0.0, top_p=1.0`（如实标注为"我们的约定值"）。
- **item 数 92 而非论文口径的 ~100**：news topic 的 subtopic 天然为 9/9/9/8/7，非缺数据。
- **≤300 词/引用格式依赖候选遵循 prompt**：不遵循会压低 citation 分，属被测能力，不作修正。

## 官方分数（论文 Table 2，Full 设定，供选对齐基准）

见 benchmark-onboard §7 收尾环节单独产出的分数表（Joint/Coverage/Citation，标注评测 API
channel 可用性），此处不复制以免与论文原文漂移。
