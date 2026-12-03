# CodeMMLU — onboarding reference

Fact-source anchoring for the CodeMMLU integration. **Everything here is anchored to the
official paper, the official repository at a pinned tree sha, or the official leaderboard**
(see §1). Where no official position exists, the value is labelled **[user decision]** or
**[our convention]** with the date.

## 0. 默认测评范围 = 冻结的 3000 题（**横向比较基准**）

> **默认 config = `configs/datasets/codemmlu.json`，它指向冻结的 3000 题快照。**
> 任何人照本文档跑，拿到的都是同一批题——这是跨模型分数可比的前提。

| config | 数据 | 题数 | 用途 |
| --- | --- | --- | --- |
| **`codemmlu.json`**（默认） | `codemmlu_fund3000.jsonl` | **3000** | **横向比较基准**（固定集合） |
| `codemmlu_full.json` | `codemmlu.jsonl` | 19878 | 全量，**唯一可对官方榜**的口径 |
| `codemmlu_fundamental.json` | `codemmlu_fundamental.jsonl` | 8375 | Fundamental-task 全量（中间产物） |

**冻结的 3000 题构成**（用户 2026-10-10 拍板）：

| 子集 | 题数 | 占比 | 处理 |
| --- | --- | --- | --- |
| `fill_in_the_middle` | 2129 | 71.0% | 全保留 |
| `execution_prediction` | 631 | 21.0% | 从 6006 题确定性筛出 |
| `code_completion` | 164 | 5.5% | 全保留 |
| `code_repair` | 76 | 2.5% | 全保留 |

**怎么保证"每次都是同一批题"**（三道保险）：
1. **已落盘冻结**：`codemmlu_fund3000.jsonl`，snapshot SHA-256
   `b4591daced72fd5a68799cec31e5a0c6762366191119b7b84711a59536ac2bd1`；config 直接读该文件，`sampling.max_samples=null`
   不启用任何运行时抽样。
2. **筛选可复现**：631 题 = 按 `sha256("codemmlu-fund3000:" + item_id)` 排序取最小的 631 个。
   只依赖题目 ID，不依赖 RNG 状态，任何机器/Python 版本都能重算出同一批。
3. **明文 ID 清单**：`codemmlu_fund3000.ids.txt`（SHA-256 `20c2a81b862f2f2d3cdeba0abd1e55e2a2533d52c05402411b55a091e4a883bd`），
   可随时逐行核对。`scripts/`（本次新增的 freeze 脚本）在快照已存在时**拒绝重新生成**，防止误覆盖。

> ⚠️ **抽取口径**：当前主分用 `declaration`（末次显式声明，见 §4）。2026-10-12 之前
> 用的是 `nostop` 口径，两者对推理模型差异可达 **+46pp**——跨时间比较分数时务必确认口径，
> `eval_record.json` 的 `extraction_variants` 里四个口径都有。
>
> ⚠️ **口径铁律**：这 3000 题的分数**只能和跑同一冻结集合的模型比**。
> 与全量 19878 题的分数**不可比**（`execution_prediction` 占比 21.0% vs 30.2%），
> 也不能拿去对官方榜。要对榜请用 `codemmlu_full.json`。
>
> ⚠️ 集合内含 **2 道任何模型都答不对的题**（`fill_in_the_middle::rt01629` 金标 `F`、
> `rt02294` 金标 `G`，超出官方抽取正则的 A-E 范围，属上游数据缺陷）。按约定计 0 分进分母，
> 使所有模型统一低约 0.067pp；因是固定集合，**不影响横向比较**。

## 1. Provenance

| Item | Value | Source |
| --- | --- | --- |
| Benchmark | CodeMMLU — *A Multi-Task Benchmark for Assessing Code Understanding & Reasoning Capabilities of CodeLLMs* | ICLR 2025 Poster |
| Paper | arXiv:2410.01999 (v4, 2025-04-09) | https://arxiv.org/abs/2410.01999 |
| Official repo | `FSoft-AI4Code/CodeMMLU` | https://github.com/FSoft-AI4Code/CodeMMLU |
| Pinned tree sha | `2999a6a888734a9dc48cc84d8a77a8311e9ca245` | git/trees API |
| PyPI | `codemmlu==0.0.2.1` — `task_utils.py` is byte-identical to the pinned repo file | `diff -q` against the wheel |
| HF dataset | `Fsoft-AIC/CodeMMLU` | https://huggingface.co/datasets/Fsoft-AIC/CodeMMLU |
| HF revision | `f7c1221269df3609eb5c3023770126839e24e608` (lastModified 2025-05-12) | HF datasets API |
| Leaderboard | https://fsoft-ai4code.github.io/codemmlu/ (`static/data/results.json`) | fetched 2026-10-09 |
| License | MIT | repo `LICENSE`, HF card |
| Institution | FPT Software AI Center; Hanoi Univ. of Science & Technology; Fulbright Univ. | paper |
| Citations | 29 total / 2 influential | Semantic Scholar batch, 2026-10-09 |

## 解码配置速查表 <!-- decode-config-table -->

> 表内为 config / 专属脚本的**实际运行值**（非重新推导）。统一默认矩阵见 benchmark-onboard §10。

| 阶段 | max_workers | temperature | top_p | max_tokens | timeout_s | 模型 / 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| rollout（待测） | 32 | **1.0** | 1 | **65536** | 1200 | 走 `rollout.json`；temp 1 = 本 skill 统一矩阵（用户 2026-10-09 二次拍板）；官方 CLI 默认是 greedy `0.0`，回对榜口径传 `--temperature 0.0`；`allow_truncated=true` |
| judge | — | — | — | — | — | **无 LLM judge**：100% 规则式选项字母抽取 + 准确率（`codemmlu_eval.py` 内嵌官方 `process_response` + `parse_answer`），不需要 judge endpoint |

**[user decision 2026-10-09, 二次拍板]** 本 bench 默认 `temperature=1`，与本 skill 统一矩阵一致。官方 CLI 默认是 greedy `0.0`（对榜口径），要复现榜单须显式传 `--temperature 0.0`。⚠️ temp 1 是采样口径，与榜单 greedy 分**不可比**且有跑间噪声（gpt-4o 实测 72 题 3 跑 stdev 1.13pp，全量按 √n 收敛）。**已归档的 gpt-4o 对齐跑（68.06%）用的是 temp 0。**`max_tokens=65536` 偏离官方 CLI 的 `128`：官方 128 是为 base 模型补全 `"Answer: "` 设计的，chat/推理模型需要更大空间才能说出选项。

## 2. Scoring = 100% rule-based. ZERO LLM-judge calls.

CodeMMLU 是选择题：从候选回复里抽出选项字母，与金标字母比较。**官方 pipeline 里没有任何
LLM judge**。因此走**专属脚本**接入（同 JSONSchemaBench / LIFBench），dataset config 的
`judge` 块是 schema 占位、永不触发。

### 2.1 ⚠️ 官方仓库没有可运行的打分代码

这是本次接入最重要的事实：

- `src/codemmlu/evaluator.py::acc_evaluate()` 函数体是 **`pass`**（空实现）。
- 两个 backend（`backends/hf.py`、`backends/vllm.py`）的 `generate()` 都留着注释
  `# TODO: process response and extract answer`。
- `grep -rn "parse_answer\|process_response" src/` **只命中两个 `def` 行本身**，没有任何调用处。
- 打分靠**邮件提交**给作者：`data/README.md` 要求发 `<task_id> <answer>` 格式到
  `<CONTACT_EMAIL>`，作者侧脚本未公开。

所以：**抽取函数是官方原文，但它们的调用方式不是官方口径**（见 §4）。

### 2.2 Ported source (embedded verbatim, SHA-locked)

`scripts/codemmlu_eval.py` 内嵌以下官方源码，逐字复制不改写；`prepare_codemmlu.py` 对 prompt
模板做载入期 SHA 自校验。

| Upstream (at pinned tree sha) | Role |
| --- | --- |
| `src/codemmlu/task_utils.py::parse_answer` | 三级回退选项字母抽取 |
| `src/codemmlu/task_utils.py::process_response` | 停止符截断 + 去标点 + 多字符 token 小写 |
| `src/codemmlu/task_utils.py::_stop_at_stop_token` | `process_response` 的截断辅助 |
| `src/codemmlu/task_utils.py::CodeMMLU.__init__` 的 `stop_words` | `['\n\nQ:', '\n\nQuestion:', '\n\n###', '\n#', "\n</", "\n```"]` |
| `src/codemmlu/prompts/_general.py::zeroshot` | 5 个知识类子集的 prompt |
| `src/codemmlu/prompts/_codecomp.py::zeroshot` | `code_completion` |
| `src/codemmlu/prompts/_fim.py::zeroshot` | `fill_in_the_middle` |
| `src/codemmlu/prompts/_coderepair.py::zeroshot` | `code_repair` |
| `src/codemmlu/prompts/_defect.py::zeroshot` | `execution_prediction`（上游代码名 `defect_detection`，见 §7） |

模板 SHA-256（本次计算，`prepare_codemmlu.py::TEMPLATE_SHA256` 载入期校验）：

| 模板 | SHA-256 |
| --- | --- |
| `GENERAL_ZEROSHOT` | `689ed0a1f58571579468e71226bdabb3c7d5a3e72a9cd83cfa488994eb2172fb` |
| `CODECOMP_ZEROSHOT` | `4fe3cd4be7f41e6906ac2211d352dd1f770de95d04d702329e50a8ced2f80fab` |
| `FIM_ZEROSHOT` | `fe28acc0aaa58a40da97c890905401cecfdbfcbfa8a391e30ca453bff40976a3` |
| `CODEREPAIR_ZEROSHOT` | `2c8e5a1e83b36137cc4dad784c74164b02805d7b9de14d76359c9e518a76eae6` |
| `DEFECT_ZEROSHOT` | `74315ca5b34fd558633d6a5f43d714dc2ea56b9fc650691cbd42d38e33662433` |

> ⚠️ **模板里有 2 处行尾空格必须保留**：`_codecomp` 的 `about \nprogramming` 与
> `following \ncode snippet`，`_coderepair` 的 `results. \nWhich`。首次手抄时丢了这些空格，
> 靠与上游 diff 才发现——**永远用上游字节，不要手敲**。另有上游自带的错别字
> （`cot_*` 写 `software devopment`）同样照抄不改（本次只用 zeroshot，不受影响）。

### 2.3 官方抽取三级回退（`parse_answer`）

```python
extract = re.search(r"answer is (\(*[A-E][\).]*)", example, flags=re.IGNORECASE)   # 1
extract = re.search(r"(\(*[A-E][\).]*) is correct", example, flags=re.IGNORECASE)  # 2
match   = re.findall(r"(A|B|C|D|E)", example)   # 3: 取第一个大写 A-E
```

行为要点（**全部是上游故意的，不要"改进"**）：
- 1/2 级带 `IGNORECASE` 且**不做 `upper()`**，可能返回小写字母（如 `'a'`）；我们只在比较时忽略大小写。
- 3 级**只匹配大写**，取全文**第一个**命中。
- 上游注释掉了 `if len(match) > 1: return None`，所以**多字母回复不判废**。
- 范围只到 **`A-E`**，金标为 `F`/`G` 的行永远无法命中（见 §8）。

### 2.4 Metrics (official)

- **headline = micro-average accuracy**：`正确数 / 全部行数`。
- 另报榜单的三个分类列（syntactic / semantic / fundamental-task）与 9 个子集各自 accuracy。
- 未抽出选项（`parse_answer` 返回 `None`）→ **计入分母、不得分**。论文 §4.1 原文：
  "The model response is required to be parsable; otherwise, it will be marked as unanswered."

## 3. 聚合方式 = micro-average（数值反推验证，非源码读出）

榜单没公布聚合方式、官方也没有聚合代码，所以用论文 Table 9（zeroshot 逐子集分）× HF 行数反推：

| 口径 | 反推值 | 榜单 `results.json` |
| --- | --- | --- |
| **micro（全 19,878 行加权）** | **61.62** | `pass@1.complete` = **61.65** ✅ |
| macro（9 子集算术平均） | 72.02 | ❌ 差 ~10pp |
| syntactic micro | **52.78** | `syntactic_accuracy` = **52.78** ✅ |
| semantic micro | **76.25** | `semantic_accuracy` = **76.26** ✅ |
| realtask micro | **60.92** | `realtask_accuracy` = **60.92** ✅ |

三个模型（Claude 3.7 Sonnet / 3.5 Sonnet / 3.5 Haiku）× 4 个字段全部吻合到 **±0.03pp**
（残差来自论文表格只保留 2 位小数）。**结论：micro-average，且榜单分基于 HF 这版 19,878 行、
zeroshot 模式。** 论文 Table 3 脚注写的 "accuracy average among all subject" 措辞像 macro，
但数值是 micro。

## 4. ⚠️ 抽取管道 = 末次显式声明（`declaration`）**[user decision 2026-10-12]**

因为 §2.1（上游两个函数都没被调用），**调用链没有官方口径**，必须自行决定。本节记录两轮
决策：2026-10-09 先定了"小写化但跳过截断"，2026-10-12 实测发现它对推理模型系统性错判，
改为**末次显式声明**。

### 4.1 官方抽取器的致命假设：答案在前

`parse_answer` 第 3 级是 `re.findall(r"(A|B|C|D|E)", text)[0]`——**取全文第一个大写 A-E**。
这只在"答案出现在回复开头"时成立。推理模型的典型回复是**先逐项分析再在末尾下结论**：

```
Analysis of Options:
*   **(A)** This solution iterates through pairs. However, its logic is inverted. ...
*   **(B)** ...
Therefore, option (D) implements the correct algorithm.

Answer: (D)
```

第一个大写 A-E 是选项枚举的 `(A)` → 抽成 A，而模型明明选了 D。

### 4.2 实测规模（冻结 3000 题，已独立复核）

| 模型 | 回复中位字符 | 答案位置 | `extracted='A'` 占比 | 按金标分组准确率 A/B/C/D |
| --- | --- | --- | --- | --- |
| qwen3.8-27b | 311 | **最前** | 24.8% | 0.872 / 0.892 / 0.887 / 0.886（平） |
| qwen3.6-35b-a3b | 1030 | 混合 | 34.0% | 0.761 / 0.689 / 0.656 / 0.683 |
| **qwen3.5-35b-a3b** | **2227** | **最末** | **72.4%** | **0.827 / 0.197 / 0.211 / 0.220** |

qwen3.5 那条曲线是**"恒答 A"的特征**，不是能力曲线（金标分布本身是均衡的
A756/B772/C754/D713）。qwen3.8 之所以没中招，纯粹因为它的回复短且答案在最前——
**这也是 2026-10-09 选型失误的根因：当时用 108 条 gpt-4o 回复做决策，而 gpt-4o 恰好是
"短回复 + 答案在最前"，那个样本集结构性地无法暴露此缺陷。**

第二个缺陷：约 56 条回复用 `\boxed{B}`，被官方小写化步骤毁掉
（`boxedB` → 去非字母数字 → 长度>1 → 小写成 `boxedb`，字母消失）。

### 4.3 修复：`parse_declaration()`

取**最后一次**显式答案声明，在**任何小写化之前**跑（所以 `\boxed{}` 完好）。模式（按
`codemmlu_eval.py::_DECLARATION_PATTERNS`，全文取结束位置最大的那个匹配）：

| 模式 | 覆盖形态 |
| --- | --- |
| `\boxed{X}` | `Answer: \boxed{B}`、`\boxed{(E)}` |
| `correct (answer|option|choice|solution) is X` | `The correct answer is: **(C)**` |
| `answer is X` | 官方 tier1 的超集 |
| `answers?[*\s]*[:\-–—][*\s]*X` | `Answer: (D)`、`**Answer:** **(C)**`、`**Answer**: (D)`、`Answer:** B` |
| `X is (the )?correct` | `(A) is correct` |
| `option X` 在行尾 | `Therefore, option (D).` |

抽不到声明 → **回落 §4.4 的旧 `nostop` 口径**，所以"从不声明选项"的回复行为与修复前完全一致。

> **刻意收窄的改动范围**：字母仍限制在 **A-E**，与官方抽取器一致。本次只改"**在哪里读
> 字母**"，不改"**哪些字母合法**"——两个变量同时改会让前后差值无法归因。因此金标为
> `F`/`G` 的 4 行仍然不可答（§8）。

### 4.4 四个口径（全部逐条记录）

`judgments.jsonl` 每行带 `variants.{declaration,nostop,strict,official}`，
`eval_record.json` 带 `extraction_variants`（各自 accuracy + no_letter 计数）。
**换口径无需重跑推理**，直接对 `rollouts.jsonl` 重打分即可。

| 口径 | = 什么 | 状态 |
| --- | --- | --- |
| **`declaration`** | 末次显式声明（含 `\boxed{}`）→ 回落 `nostop` | ✅ **当前对榜主分** |
| `nostop` | 官方小写化（跳过停止符截断）+ 三级正则 | 2026-10-09 至 10-12 的主分 |
| `strict` | 只用 `parse_answer(原文)` | 诊断用 |
| `official` | 上游两函数原样串联 | 诊断用 |

### 4.5 修复前后（实测，非估算）

| 模型 | `nostop`（旧主分） | **`declaration`（新主分）** | Δ |
| --- | --- | --- | --- |
| qwen3.8-27b | 87.77% | **87.83%** | +0.06pp |
| **qwen3.5-35b-a3b** | 36.47% | **83.13%** | **+46.67pp** |
| qwen3.6-35b-a3b | 69.70% | **78.93%** | +9.23pp |
| gpt-4o（全量 19878） | 68.06% | **69.94%** | +1.88pp |

**模型排序因此翻转**：修复前 qwen3.8 > qwen3.6 > qwen3.5；修复后
qwen3.6（78.93）< qwen3.5（83.13）< qwen3.8（87.83）。

### 4.6 回归检验（这是判定修复正确性的依据）

对全部 **28,878 条真实 rollout** 逐条比对旧/新口径：

| 模型 | n | wrong→right | right→**WRONG** | 其中真回归 |
| --- | --- | --- | --- | --- |
| qwen3.8-27b | 2981 | 2 | 0 | **0** |
| qwen3.6-35b-a3b | 3000 | 306 | 29 | **0** |
| qwen3.5-35b-a3b | 3000 | 1518 | 119 | **0** |
| gpt-4o | 19878 | 684 | 318 | **0** |

**裁定方法**：对每条 right→WRONG，独立重读模型声明，检查是否等于新抽取值。相等 ⇒ 合法
修正（模型真答错，旧抽取器只是偶然命中金标）；不等 ⇒ 真回归。结果 **466/466 全部合法，
真回归 0 条**。

典型案例（`code_repair::rt00171`，golden=D）：模型原文
`Option (C) is the precise and correct correction. ... Answer: (C)`——模型选 C 确实错了，
旧口径却给出 `d`（tier1/2 的 IGNORECASE 偶然命中）而判对。新口径忠实读出 C 并判错。

单测：`scripts/test_codemmlu_eval.py::TestDeclarationExtractor` 9 项（含陷阱、`\boxed{}`、
markdown 变体、负例、字母范围、回落路径），全套 53 项绿。

### 4.7 ⚠️ 与官方榜的张力（重要）

修复让 gpt-4o 的对榜差距**变大**：

| 口径 | gpt-4o 全量分 | vs 榜单 67.0 |
| --- | --- | --- |
| `nostop` | 68.06% | +1.06pp |
| **`declaration`** | **69.94%** | **+2.94pp** |

榜单由作者用**未公开脚本**打分（§2.1），很可能就是官方那种"取第一个字母"的实现。所以
**抽取越准，反而离榜单越远**——原先 +1.06pp 的吻合有运气成分。

**实务建议**：
- **比较模型真实能力** → 用 `declaration`（当前主分）
- **对官方榜** → 读 `extraction_variants.nostop` 或 `.official`，并注明口径

## 5. Data schema

- **格式**：HF parquet，9 个 config，**每个只有 `test` split**（无 train/validation）。
- **总行数 19,878**（datasets-server `/size` 与 `cardData.dataset_info` 互证）。

| config | rows | 榜单分类 | parquet SHA-256（本次下载） |
| --- | --- | --- | --- |
| `api_frameworks` | 701 | syntactic | `d06e58a4429fc6d8...` |
| `programming_syntax` | 6216 | syntactic | `ceee643a6663effa...` |
| `software_principles` | 2826 | semantic | `c033cf08c1ae9d66...` |
| `dbms_sql` | 389 | semantic | `d467c85e924ff40a...` |
| `others` | 1371 | semantic | `050e8894b70eec82...` |
| `code_completion` | 164 | fundamental | `a787cc64fdf43fac...` |
| `fill_in_the_middle` | 2129 | fundamental | `b422b251fb8a9659...` |
| `code_repair` | 76 | fundamental | `d902acefc58836df...` |
| `execution_prediction` | 6006 | fundamental | `e56abc6a34a982b0...` |
| **TOTAL** | **19878** | syn 6917 / sem 4586 / fund 8375 | |

- **逐题字段**：`task_id`(str) / `question`(str) / `choices`(Sequence[str]) / `answer`(str)；
  `fill_in_the_middle` 多一个 `problem_description`(str)。
- **`answer` = 大写选项字母**（"A"/"B"/"C"/"D"...），不是索引、不是选项原文。实测 4 个子集确认。
- **选项数不固定**：实测 1–6 个都有（4 选项占绝大多数，另有 37 行金标 `E`、2 行金标 `F`）。
  这解释了官方正则为何覆盖 `A-E`。
- **`task_id` 全局唯一**：知识类 `k#####`，能力类 `rt#####`，`rt` 系列在 4 个子集间连续不重叠。

> ⚠️ **论文 Table 2 的行数与 HF 实际不一致**（如 `software_principles` 3,246 vs 2,826，
> `api_frameworks` 740 vs 701）。§3 的 micro 反推用 **HF 行数**吻合到 0.03pp，证明**榜单分基于
> HF 这版数据**，论文 Table 2 是早期稿。**一律以 HF 为准。**

### 5.1 Prepared row contract (`prepare_codemmlu.py`)

```
{
  "id": "<subset>::<task_id>",          # 全局唯一，脚本断言
  "prompt": "<官方 zeroshot 模板渲染结果>",
  "messages": [{"role":"user","content":"<同 prompt>"}],
  "reference": "<金标字母>",
  "metadata": {
    "subset": "<9 个之一>",
    "category": "syntactic|semantic|fundamental",
    "task_id": "<原始 task_id>",
    "answer": "<金标字母>",
    "num_choices": <int>,
    "golden_out_of_range": <bool>,     # 金标超出本行选项数
    "golden_beyond_regex": <bool>      # 金标在官方 A-E 之外
  }
}
```

- **选项渲染**：`(A) xxx\n(B) xxx`，**原序不打乱**（上游 `_preprocess` 用
  `enumerate(choices)`；`grep -rn 'permut|shuffle|random' src/` 零命中）。论文提到的
  permutation 是附录在 `code_completion` 上的 bias 消融实验（Table 4/8），**不是榜单流程**。
- **金标零泄漏**：`build_prompt` 不把 `answer` 传进 `format()`；prepared 全量实测
  "prompt 含 `Answer:\s*[A-G]` 的行数 = 0"。
- **prompt 投递**：整段官方 completion 风格 prompt 作为**单条 user message**
  **[user decision 2026-10-09]**。上游完全没有 chat template（只有默认空串的
  `instruction_prefix`/`assistant_prefix`），所以无官方 chat 口径可锚定。

快照 SHA-256：`95b63bd6331e48e9d984ee7fff71b477e24f17a68e236e9934664c76087d03f2`
（落点 `./datasets/CodeMMLU/prepared/codemmlu.jsonl`，
39.7 MB；两次独立运行 SHA 一致，确认可重复）。

## 6. Official leaderboard (选对齐基准用)

`https://fsoft-ai4code.github.io/codemmlu/static/data/results.json`，抓取于 2026-10-09。
`pass@1.complete` 即榜单 **CodeMMLU 总分**（micro）。

| Model | CodeMMLU | Syntactic | Semantic | Fundamental |
| --- | --- | --- | --- | --- |
| GPT-4o | **67.0** | 未获取到 | 未获取到 | 未获取到 |
| o3-mini | 62.36 | — | — | — |
| Claude 3.7 Sonnet | 61.65 | 52.78 | 76.26 | 60.92 |
| Claude 3.5 Sonnet | 59.81 | 52.23 | 73.45 | 58.56 |
| Claude 3.5 Haiku | 57.25 | 49.24 | 68.20 | 57.83 |
| Llama3.1 70B Instruct | 60.0 | — | — | — |

> ⚠️ **论文与榜单冲突**：论文 Table 3 的最优是 o3-mini 62.36，GPT-4o 只有 **56.40**；榜单
> GPT-4o 却是 **67.0**。论文里 GPT-4o 与 QwenCoder2.5-32B 两行数字完全相同，疑似复制错误。
> **对齐以榜单为准**，并在报告里注明口径。
> 榜单 JSON 另有拼写错误（如 "Cluade 3.5 Haiku"）。

覆盖：GPT / o1 / o3-mini ✅、Claude ✅、Qwen / QwQ ✅、DeepSeek V3/R1 ✅、Llama / Phi / Yi /
InternLM ✅；**Gemini ❌、GLM ❌**。

## 7. ⚠️ `defect_detection` vs `execution_prediction` 命名分裂

- 上游代码 `task_utils.py::REALWORLD_TASK` 第 4 项是 **`defect_detection`**，`get_prompt` 也只认它。
- **HF 数据集上该 config 叫 `execution_prediction`**，`defect_detection` 在 HF 上**不存在**
  （`/first-rows?config=defect_detection` 返回 `{"error":"Not found."}`）。
- 论文 Table 2/9 用的是 "Execution Prediction"。旧 loading script
  `data/codemmlu/codemmlu.py::_SUBJECTS` 里还是老名字。

**后果：官方 CLI 跑这个子集现在两条路都不通**——`--subset defect_detection` 在
`load_dataset` 处失败（HF 无此 config），`--subset execution_prediction` 在 `__main__.py` 的
`assert args.subset in ALL_TASK` 处失败。两者语义完全对应（选项就是 Runtime Error /
Compile Error / TLE / MLE / No abnormally found，与 `_defect.py` few-shot 示例一致）。

**本接入取法**：数据用 HF 的 `execution_prediction`，prompt 用 `DEFECT_PROMPT`。
没找到官方改名的 commit message 或 issue（**未获取到**）。

另注：`--subset all` 在当前版本**会 AssertionError**（0.0.1 → 0.0.2.1 的 diff 删掉了
`ALL_TASK` 里的 `"all"`），但 README 仍写 `--subset all`，官方也没给跑全量的脚本。

## 8. 5 行永远答不对的题 **[user decision 2026-10-09: 保留、计 0、计入分母]**

全量扫描发现 5 行无论模型怎么答都不可能判对：

| id | 选项数 | 金标 | 原因 |
| --- | --- | --- | --- |
| `programming_syntax::k05100` | 6 | `F` | 超出官方 `A-E` 正则，抽取器永不返回 F |
| `programming_syntax::k05270` | 6 | `F` | 同上 |
| `fill_in_the_middle::rt01629` | — | `F` | 同上 |
| `fill_in_the_middle::rt02294` | — | `G` | 同上 |
| `others::k10418` | **2** | `C` | 金标超出本行自身选项数（只渲染出 (A)(B)） |

用户决定**全部保留**、计 0 分、计入分母，使 headline 分母与榜单的 19,878 一致。
`metadata.golden_out_of_range` / `golden_beyond_regex` 分别标记两种成因，
`judgments.jsonl` 逐行带这两个 flag 便于质检。

## 9. 已知不可对齐项 / 坑点

- **抽取管道无官方口径**（§2.1/§4）：榜单由作者用未公开脚本打分。这是本 bench **最大的
  对齐不确定性**——我们的管道选择直接影响分数，而没有官方实现可比对。
- **chat 口径无官方锚点**（§5.1）：上游无 chat template，榜单上那些 instruct/闭源模型
  究竟用什么 prefix 跑的**未获取到**（`results.json` 只有一个 `"prompted": true` 字段、无说明）。
- **markdown 截断**（§4.1）：`process_response` 的停止符会砍掉 chat 模型的 markdown 回复。
- **答案位置偏差严重**：论文附录 Table 4/8 实测 CodeLlama-7B-Python 在金标位于 A 时得
  **0.00**、位于 B 时得 **90.24**；平均而言金标在 "A" 时掉 25%、在 "B" 时涨 15.49%。
  说明部分模型的分数很大程度来自位置偏好而非理解。**本接入按官方原序渲染、不做打乱**
  （与榜单一致），但解读分数时要意识到这一点。
- **论文多处自相矛盾**：题量（19,912 vs HF 19,878）、Table 2 行数、GPT-4o 分数（论文 56.40
  vs 榜单 67.0）、"40 个模型"实际列出更少。一律以 HF 数据 + 榜单为准。
- **抗污染较弱**：只靠"改造成 MCQ + 合成干扰项"，有困惑度/5-gram 对比显示优于 CodeScope /
  CodeApex，但**没有时间切分或滚动更新**。
- **prompt_mode 推断**：榜单**几乎确定是 zeroshot**（用论文 Table 9 对上了 3 模型 × 4 字段），
  但榜单页面和 `results.json` **没有任何字段显式声明 prompt_mode**——这是数值推断而非官方声明。

## 9.5 接入验收记录（2026-10-09）

**产物目录结构**（走 `codemmlu_run.py`，不传 `--output-dir` 落兜底地址）：
`./self-eval_results/eval_report/CodeMMLU/<model>-CodeMMLU-<date>-v<N>/`
里有 `rollouts.jsonl` / `run_manifest.json` / `progress.log` / `eval_record.json`，
打分产物在其 `scoring/` 子目录（`judgments.jsonl` + `eval_record.json`）。

**§6.5 CHECK 表结果**：

| # | 项 | 结果 |
| --- | --- | --- |
| C1 | timing 三字段 | ✅ `{rollout_seconds, judge_seconds, total_seconds}` 齐全 |
| C2 | usage + endpoint 非 null | ✅ endpoint 从 run_manifest 读到；`usage.judge = null`（规则式打分，正确） |
| C3 | 兜底 output-dir | ✅ 落 `gpt-4o-CodeMMLU-20261009-v1`，再跑递增 `-v2` |
| C4 | partial + 恒定分母 | ✅ 单测覆盖三态；失败样本计 0 进分母（2 题 1 对 → 0.5） |
| C5 | 截断残文送 judge | ✅ `allow_truncated=true`；实跑 truncated=0 |
| C6 | progress.log | ✅ 6 行表头 + 每题 OK/FAIL，roll/judge 双计数器；多跑分母 items×runs |
| C7 | RESULT footer | ✅ 5 个分数键齐全、`74.44%` 正确渲染（曾因存百分比而打成 `7444.44%`，已改存 0..1 分数） |
| C8 | 分数键进白名单 | ✅ `_EXTRA_SCORE_KEYS` 加了 5 键 |
| C9 | 多跑 + 自动补跑默认关 | ✅ `--runs 2` 池化出 mean±stdev；`MAX_REDO_ROUNDS=0`、`--runs` 默认 1 |
| C10 | 速查表 | ✅ 本文件 `<!-- decode-config-table -->` |
| C11 | 只增不改回归 | ✅ 全测试 282/286（**4 个失败是既有的** `test_prepare_aa_lcr`，已用 pristine 副本验证与本次改动无关）；4 个通用 bench 的 dry-run 输出与改前**逐字节一致**，唯一差异是 `config_sha256`（因 `shared.json` 追加白名单项必然变化）|

**gpt-4o 全量对齐跑**：`nostop` 68.06%（vs 榜 67.0，+1.06pp）；`declaration` 69.94%（+2.94pp）。见 §4.7 的口径张力说明。

**离线自检**（§0.6）：`env -i` 断网跑打分路径 → `succeeded`；两个 eval-time 脚本对
`urllib/requests/urlopen` 的引用数为 **0**（联网只在 `prepare_codemmlu.py` 下载阶段）。

**冒烟实跑**（gpt-4o，temp 0，全 9 子集分层各 10 条 = 90 题）：
`accuracy 74.44%`（syntactic 70.00 / semantic 66.67 / fundamental 82.50），
coverage 1.0，unparsable 1，耗时 rollout 91.9s / judge 0.03s，53,755 tok。
（该冒烟跑用的是当时的 `nostop` 口径；2026-10-12 主分已改为 `declaration`，见 §4。）

**单测**：`scripts/test_codemmlu_eval.py` 25 项（含与上游 `parse_answer` 的**逐输入
差分测试**）+ `scripts/test_prepare_codemmlu.py` 19 项，全绿。

## 10. 启动命令

```bash
# 1) 准备数据（走代理；只在此阶段联网）
python3 scripts/prepare_codemmlu.py

# 2) rollout config（已服务的模型名 → OpenAI-compatible API）
python3 scripts/prepare_rollout.py gpt-4o --output /tmp/rollout_codemmlu.json

# 3) dry-run（本地/直连 endpoint 时可取消代理）
unset http_proxy https_proxy
export no_proxy=localhost,127.0.0.1
python3 scripts/codemmlu_run.py \
  --config configs/shared.json \
  --dataset-config configs/datasets/codemmlu.json \
  --rollout-config /tmp/rollout_codemmlu.json \
  --dry-run

# 4) 正式跑（不传 --output-dir 则落兜底地址
#    ./self-eval_results/eval_report/CodeMMLU/<model>-CodeMMLU-<date>-v<N>/）
python3 scripts/codemmlu_run.py \
  --config configs/shared.json \
  --dataset-config configs/datasets/codemmlu.json \
  --rollout-config /tmp/rollout_codemmlu.json

# 只重打分（不重跑 rollout）
python3 scripts/codemmlu_eval.py --rollouts <run_dir>/rollouts.jsonl
```
