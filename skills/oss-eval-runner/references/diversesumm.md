# DiverseSumm 接入说明

> 本文件锚定 DiverseSumm 接入 oss-eval-runner 的**全部事实源**（逐条可核查），并说明
> 字段、评分、聚合与已知不可对齐项。动手前的事实锚定见 benchmark-onboard §3。

## 概览

- **全称**：DiverseSumm，论文 *"Embrace Divergence for Richer Insights: A Multi-document
  Summarization Benchmark and a Case Study on Summarizing Diverse Information from News
  Articles"*，Salesforce，**NAACL 2024**（arXiv:2309.09369，ACL Anthology 2024.naacl-long.32）。
- **仓库**：`https://github.com/salesforce/DiverseSumm`，**pin commit
  `42f22e34f3ad4a99072820eb0a3b0eb0697822ce`**，License **Apache-2.0**。
- **任务**：多文档「差异摘要」（MDDS）。给同一事件的 **10 篇新闻文章**，模型产出一段
  **只覆盖文章间「差异/冲突」信息**（而非共识）的摘要。
- **本次接入设定**：**longcontext 直读设定**（对应
  `scripts/prompt_longcontext_llm.py`，一次把 10 篇文章喂进去）；**1 个 item = 1 个 story
  (`eid`)，共 245 个**。

## ⚠️ 关键锚定难点：仓库不含评测代码

**已发布的 GitHub 仓库只含「摘要生成」脚本**（`scripts/prompt_standard_llm.py` gpt-4
extract-then-summarize；`scripts/prompt_longcontext_llm.py` gpt-3.5-turbo-16k 直读）+
数据生成脚本。**没有任何 metric/judge 代码，也没有 judge prompt 文本。** 论文用的 6 个
评测 prompt 只以**矢量 PDF 图**的形式存在于 arXiv 源（`arxiv.org/e-print/2309.09369`,
`figures/{coverage,faithfulness}_{likert,binary,pair}.pdf`）。本接入用 `pdfminer` 从这些
PDF 中**逐字**取回 prompt 文本。因此本文件明确区分**逐字锚定项**与**重建项**。

## 解码配置（本接入口径，统一默认矩阵）

- **待测 rollout**：`max_tokens = 65536`、`temperature = 1`、`top_p = 1`、`timeout_seconds = 1200`、`max_workers = 32`。
- **LLM judge（gpt-4o）**：`max_tokens = 4096`、`temperature = 0`、`top_p = 1`、`max_workers = 32`。
- 依 benchmark-onboard §7.3 统一默认矩阵：除非原论文 / 官方 github 源码 / 官方榜单对某项解码参数有明确硬性规定，rollout 的 `max_tokens` 默认 `65536`、judge 的 `max_tokens` 默认 `4096`（实测 judge 输出普遍 &lt; 数百 token，16384 只会触发 上游 API  gpt-4o 4096 completion cap 的间歇 HTTP 400）。本 bench 官方未硬性规定输出长度，故采用默认。

## 事实源锚定表

| 事实 | 出处（commit `42f22e3`） | 值 / 校验 |
| --- | --- | --- |
| 数据文件 | `data/diverse_summ.json` | SHA-256 `bbe9ea3e…30dbdc6`，list 长度 **245** |
| story 结构 | 同上 | `eid` / `articles`[恰好 10]{aid,title,url,domain,content} / `question_answers` |
| QA 结构 | 同上 | `question_answers`[{`question`, `answer_groups`:[[{`answer`,`aid`}]]}] |
| QA 统计 | 实测 | 每 story QA 数 1–10（均值 2.49）；总 611 QA；answer_groups/q 2–10（均值 3.41） |
| 文章长度 | 实测 | words p50 549 / p90 1165 / max 11526；2450 篇中仅 **1 篇** > 10000 word_tokens（触发截断） |
| 候选 prompt（本设定） | `scripts/prompt_longcontext_llm.py:format_prompt_summary` | SHA-256(整文件) `342019ce…51023b`，**逐字执行**（见下） |
| 候选 system prompt | 同上 | `"You are a helpful assistant that reads instructions carefully."` |
| judge 模型（论文） | 论文正文/表 | **gpt-4 / gpt-4-0613** |
| judge prompt（coverage-likert） | `figures/coverage_likert.pdf` | PDF SHA-256 `983227b1…b3f880`，逐字取回 |
| judge prompt（faithfulness-likert） | `figures/faithfulness_likert.pdf` | PDF SHA-256 `21e8897d…09e5c5`，逐字取回 |
| judge prompt（coverage-binary） | `figures/coverage_binary.pdf` | PDF SHA-256 `8b31d230…0a63b957`（备选，未采用） |
| 推荐协议 | 论文 Table 5 `protocol_correlation`（Kendall Tau） | Coverage-QA-pairs-Likert-GPT4 **36.75**（最佳）；Faithfulness-Article-Likert 21.18（预算备选） |
| 聚合口径 | 论文 Table 6 `size_coverage`（automatic coverage-Likert QA-pairs GPT-4） | **各 story 原始 1–10 评分求均值** |

## 候选 prompt 的逐字保真做法（关键设计）

`prepare_diversesumm.py` **不重抄** prompt，而是从**校验过 SHA-256** 的官方源里切出
`format_prompt_summary` 函数体并 `exec` 它（注入 `word_tokenize`）来构造每条 `messages`。
这保证：(1) 10 篇文章按**原序**渲染为 `Article {idx} \n ==== \n{content}\n`；
(2) 那唯一 1 篇超 10000 word_tokens 的文章，被**和上游一模一样地** `word_tokenize(...)[:10000]`
截断（依赖 nltk `punkt`）；(3) user 内容里的字面缩进/围栏与上游逐字节一致。行以
`messages`（system+user）落 prepared JSONL，通用 `self_eval.py` rollout 用
`row["messages"]` 直发（已核 `run_rollout` 行为）。

## 逐字项 vs 重建项（诚实标注）

- **逐字**：候选 prompt（exec 官方源）、coverage/faithfulness Likert 的 prompt 模板正文、
  1–10 量表、`"[[rating]]"` 输出格式、`[QAs]`/`[ARTICLE]`/`[SUMMARY]` 占位符。
- **重建点 1**：PDF 图内的句内换行是排版折行，重建为连续散文（不改任何词、量表、格式）。
- **重建点 2**：`[QAs]` 的**序列化格式**（把 `question_answers` 展平成 "Question i / Answers /
  - ans"）——论文只给占位符，未给序列化代码，保守确定性重建。
- **重建点 3**：从候选输出里**抽取摘要正文**（剥 ```Summary: […]``` 围栏；无围栏则整段送判）。

## 交付物（全部新增文件）

| 文件 | 作用 |
| --- | --- |
| `scripts/prepare_diversesumm.py` | git clone（走代理）pin commit → 校验数据 + prompt 源 SHA → exec 官方 `format_prompt_summary` 产 245 行 prepared JSONL + manifest；拒绝覆盖 |
| `scripts/test_prepare_diversesumm.py` | 离线合成 story 测：官方 prompt 执行、行结构、ground-truth 内嵌、重复 eid 拒绝、拒绝覆盖 |
| `configs/datasets/diversesumm.json` | 照 summhay.json 结构；judge 块为占位（真实 prompt 由专属脚本从校验过的图文构建），gpt-4o endpoint |
| `scripts/diversesumm_eval.py` | 专属评分脚本：逐 story 一次 gpt-4o Coverage-Likert（`--faithfulness` 时另逐文章 10 次）；产 run_manifest/judgments/eval_record |
| `scripts/test_diversesumm_eval.py` | 离线测：rating 解析、摘要抽取、QA 序列化、文章回收、聚合、prompt 模板校验 |
| `references/diversesumm.md` | 本文件 |

## prepared 行格式

```json
{
  "id": "<eid>",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant that reads instructions carefully."},
    {"role": "user", "content": "<官方 longcontext prompt 逐字，含 10 篇文章>"}
  ],
  "reference": "<question_answers 的人类可读渲染，不参与打分>",
  "metadata": {
    "eid": "<eid>",
    "n_articles": 10,
    "question_answers": [ ... 逐字上游 QA 结构，供打分 ground truth ... ]
  }
}
```

## 两阶段运行

1. **候选生成**（通用）：`self_eval.py` 用 `configs/datasets/diversesumm.json` + `rollout.json`
   跑 rollout → 产 `rollouts.jsonl`。
2. **评分**（专属）：`diversesumm_eval.py --config shared.json --dataset-config diversesumm.json
   --rollouts <rollouts.jsonl> --output-dir <out> [--faithfulness]`。逐 story 用官方
   Coverage-Likert 调 gpt-4o → 解析 `[[rating]]` → 各 story 原始分求均值。
   `status=="succeeded"` 要求每个被选 story 都判成功（`coverage==1.0`）。

> **术语撞名提醒**：框架里的 `coverage==1.0` 指「样本判定完成率 100%」，与 DiverseSumm 的
> **Coverage 指标**（覆盖度评分）**同名但不同义**，勿混淆。

## 官方分数（供选对齐基准）

- **Table 2**（`llm_performance`，**人工 binary** 均值，**非自动、不可复现**）：GPT-4
  (gpt-4-0613, extract-then-summ) Faith 95.63 / Cov **36.58**；GPT-3.5-Turbo-16K (direct)
  98.44 / 35.66；LongChat-7B-16K 92.49 / 30.04；Vicuna-7B 78.42 / 13.36。
- **Table 6**（`size_coverage`，**automatic** coverage-Likert QA-pairs GPT-4，原始 ~1–10 均值，
  **本管线可对齐口径**）：Llama-2 7B/13B/70B 2.29/2.53/2.81；Vicuna-v1.5-16K 7B/13B 2.00/2.02。
- judge = **gpt-4 / gpt-4-0613**。

## 已知不可对齐 / 风险项

- **judge 版本漂移（最大风险）**：论文用 gpt-4/gpt-4-0613；API channel 上
  **gpt-4/gpt-4-0613/gpt-4-turbo 全 503 "No available channel"，仅 gpt-4o 可用** →
  必须用 gpt-4o 判，coverage 评分会有系统性漂移，**属已知不可精确对齐**。
- **仓库无评测代码**：coverage/faithfulness prompt 逐字取自 PDF 图；`[QAs]` 序列化与摘要
  抽取为重建项（见上），可能与论文私有实现有细节差异。
- **Table 2 是人工评测**：不可用本自动管线复现；对齐只能对 **Table 6 的 automatic
  coverage-Likert** 口径。
- **候选解码参数**：论文未逐一公布；本框架统一 `temperature=0.0, top_p=1.0`（如实标注为
  「我们的约定值」）。
- **faithfulness 最佳协议是 Pairwise**（需第二个竞争摘要，非自包含）→ 未采用；`--faithfulness`
  提供的是 Likert 预算备选。
