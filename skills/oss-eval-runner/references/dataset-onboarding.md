# 新数据集评测构建模块

本文档是 `oss-eval-runner` 的新增数据集接入标准。数据集特有的来源、字段、
准备方式和评分细节写在各自的 `references/<dataset>.md`，本模块只保留公共
契约和构建流程。

## 支持的数据集

| dataset_id | 配置 | 独立说明 |
| --- | --- | --- |
| `AA-LCR` | `configs/datasets/aa_lcr.json` | [`aa-lcr.md`](aa-lcr.md) |
| `HardMTBench` | `configs/datasets/hardmtbench.json` | [`hardmtbench.md`](hardmtbench.md) |
| `DiscoX` | `configs/datasets/discox.json` | [`discox.md`](discox.md) |
| `IFMTBench` | `configs/datasets/ifmtbench.json` | [`ifmtbench.md`](ifmtbench.md) |
| `AcademicEval` | `configs/datasets/academiceval.json` | [`academiceval.md`](academiceval.md) |
| `WritingBench` | `configs/datasets/writingbench.json` | [`writingbench.md`](writingbench.md) |
| `ResearchRubrics` | `configs/datasets/researchrubrics.json` | [`researchrubrics.md`](researchrubrics.md) |
| `MultiChallenge` | `configs/datasets/multichallenge.json` | [`multichallenge.md`](multichallenge.md) |
| `SummHay` | `configs/datasets/summhay.json` | [`summhay.md`](summhay.md) |
| `DiverseSumm` | `configs/datasets/diversesumm.json` | [`diversesumm.md`](diversesumm.md) |
| `LIFBench` | `configs/datasets/lifbench.json` | [`lifbench.md`](lifbench.md) |
| `LongGenBench` | `configs/datasets/longgenbench.json` | [`longgenbench.md`](longgenbench.md) |
| `CodeMMLU` | `configs/datasets/codemmlu.json` (默认=冻结 3000 题；全量用 `codemmlu_full.json`) | [`codemmlu.md`](codemmlu.md) |

新增数据集时同步增加一行，不把数据集特有规则写入本模块或 `SKILL.md`。

## 配置职责

```text
configs/shared.json       └── allowlist、公共字段、采样和分布式默认值
configs/rollout.json      └── 候选模型 API 或 deployment endpoint
configs/datasets/<name>.json └── 输入快照和完整 judge 策略
configs/secrets.json      └── 公共 API key
```

新增数据集通常只需要新增数据集配置、输入准备脚本（如有）、独立参考文档和
prepared JSONL。不要复制 rollout endpoint、API key 或公共 judge 默认值。

## 最小输入契约

每个数据集必须提供：

1. 唯一且大小写固定的 `dataset_id`，并加入 `shared.json.enabled_datasets`。
2. 一个不可变的 JSONL 输入文件路径。
3. 完整的 `judge` 配置：`system_prompt`、`prompt_template`、`rubric`、
   `input_mode`、`response_format` 和 `pass_threshold`。
4. 每行唯一的非空 `id`，以及 `messages` 或 `prompt` 之一；reference 和
   metadata 按数据集需要提供。

可选配置包括 `fields`、`sampling`、`metadata_fields`、`metadata_optional_fields`、`distribution` 和
rollout 生成参数。字段映射和特殊标记只写在该数据集参考文档中。

## 评测实现

优先使用现有 judge 协议：`structured_json`、`correct_incorrect` 或
`gemba_da`。非 OpenAI-compatible 服务应新增隔离的协议适配、配置校验和
响应解析测试，不修改已有数据集行为。

只有官方指标确实是确定性规则时才使用 local evaluator。local 模式必须记录
evaluator 名称和版本，judge 请求数为 0，并保持 `judgments.jsonl` 与
`eval_record.json` 接口一致。

## 数据准备

数据保存到：

```text
./datasets/<dataset-name>/
```

准备脚本必须可重复执行，下载后校验 SHA-256，失败返回非零退出码，不覆盖旧
版本，并记录来源、版本、许可证和样本数。prepared JSONL 是输入快照，正式
运行前应记录 SHA-256 并抽查 ID、reference、metadata、Unicode 和换行。

同一 prepared 目录（`<dataset-name>/prepared/`）除 `<name>.jsonl` + `<name>.manifest.json`
外，还存放**专属脚本 bench 运行期需要的一切本地资源**（§0.7 离线自足）：官方打分源码
（vendored、SHA 锁死，如 LIFBench 的 `lifbench_scoring_vendor/`）、golden fixtures 等。
下载只在准备阶段（可开代理）发生，评测运行期一律读本地、绝不联网。

## 运行与验证

**通用协议 bench**（走 `self_eval.py`）：

```bash
python skills/oss-eval-runner/scripts/self_eval.py \
  --config skills/oss-eval-runner/configs/shared.json \
  --dataset-config skills/oss-eval-runner/configs/datasets/<dataset_name>.json \
  --rollout-config skills/oss-eval-runner/configs/rollout.json \
  --dry-run
```

**专属脚本 bench**（通用协议表达不了，走各自 `<name>_run.py`；SummHay=`summhay_run.py`、
LIFBench=`lifbench_run.py`）：入口不同但 `--config/--dataset-config/--rollout-config`
一致，同样先 `--dry-run` 核对再正式跑。

**产物目录（`--output-dir`，§4.6 强制约定）**：**改为可选**。不传时自动落到
（相对当前工作目录，即 `$WORKROOT` 下）：

```text
./self-eval_results/eval_report/[bench]/[model-or-deploy-name]-[bench]-YYYYMMDD-v[N]
```

`[bench]`=`dataset_id`；`[model-or-deploy-name]`=rollout config 的 `model`（经
`safe_name`）；`v[N]` 自动扫描同名同日递增，保证返回目录必不存在。这一个可预测目录
就是「查看地址」——`rollouts.jsonl`（轨迹）、`judgments.jsonl`（逐条打分）、
`eval_record.json`（分数 + `timing` 用时 + `usage` API 花费）、`progress.log`（人类可读
进度）全落于此。**只在需要固定落点时才显式传 `--output-dir`（须为不存在的新目录）。**

检查匹配结果、哈希、样本数、模型、endpoint、协议和并发参数后再正式运行。
**完全成功**要求 `status == "succeeded"` 且 `coverage == 1.0`；`0 < coverage < 1`
为 `partial`（报部分分 + 失败清单，见交付物段 §4.7），可用各 bench 的补跑续跑到齐。

新增数据集至少覆盖正常配置、缺失字段、重复 ID、非白名单零请求、judge
解析失败、超时/截断、输入顺序和完整 coverage。只有现有 schema 或协议无法
表达官方评测时才修改 `scripts/self_eval.py`，并补充回归测试。

## 交付物

- `configs/datasets/<dataset_name>.json`
- `references/<dataset_name>.md`
- 必要的数据准备脚本和 prepared JSONL
- 输入校验和响应解析测试
- 一次 dry-run 记录及最终产物路径

### 专属脚本（`<name>_run.py` / `<name>_eval.py`）7 项能力强制自检

走通用 `self_eval.py` 的 bench，下列 7 项**全部自动具备**（内建于 `self_eval.py`），
无需任何额外工作。走**专属脚本**的 bench（通用协议表达不了、需 per-insight judge 或
多轮会话态，如 SummHay / DiscoX / SysBench）是**独立进程，不会自动继承**这些能力，
**必须逐项手动接线**（`import self_eval as se` 复用其模块级 helper，不要重造）。
**交付专属脚本 bench 前，7 项须全部核对通过**：

1. **timing**：`time.monotonic()` 打点，record 出 `timing`={rollout_seconds, judge_seconds, total_seconds}。
2. **usage**：`se.sum_api_usage(records)`；候选 `model`/`endpoint` **必须**从该 run 的 `run_manifest.json` 的 `rollout` 块读（评分脚本自身 config 无 rollout override，直接取会是 `null`——SummHay 踩过的坑）。评分脚本按 `<rollouts.jsonl>.parent/run_manifest.json` 定位它，所以**每个 redo 轮的合并 rollouts.jsonl 旁也要放一份 manifest**（含 `rollout.model` + `se.public_endpoint`），否则补跑轮产的 record 里 `usage.tested_api.model/endpoint` 又会变 null（LIFBench 首次补跑踩到，已修）。规则式打分（无 LLM judge）的 bench，`usage.judge` 为 `null` 是**正确**的，不要硬凑。
3. **兜底 output-dir**：`--output-dir` 可选，缺省 `se.default_output_dir(dataset_id, model)`（经 `se.safe_name`，自动 `-v<N>` 递增）。
4. **partial 状态**：coverage==1.0→succeeded / 0<cov<1→partial / cov==0→failed；加 `failed_count`/`failed_item_ids`/`note`；部分分门控放宽为 valid；返回码 `0 if complete else 1`。
5. **progress.log**：`se.ProgressLog`（fork+flock 安全）+ 每题 `item_done`；多跑建一份顶层 log，分母 `items×runs`。
6. **分数汇总 footer**：跑完 `se.append_summary_footer(progress_path, record)`；本 bench 若有新分数键，加进 `render_summary_footer` 的 `_EXTRA_SCORE_KEYS`（白名单式，对他 bench no-op）。**全局约定（所有 bench 通用）**：footer 在 `Status` 之下必报 `# Failures : N`（失败个数）与 `# Truncated : N`（超长截断个数）。为此每份 `eval_record.json` 都要带 `failed_count`（本 bench 失败样本数，已计 0 进恒定分母）与 `truncated_count`（`sum(1 for row in rollouts if row.get("truncated"))`——被测模型触顶截断但保留残文送 judge 的条数）两个顶层键；`render_summary_footer` 读到才打印，缺失则省略该行（老/部分记录不报错）。专属脚本要在自己的 record dict 里手动加这两个键（通用 `self_eval.py` 已内置）。**2026-09-28 增强**：footer 的 Failures 行再按阶段拆分 `# Failures : N  (rollout R, judge J)`，并在有失败时追加 `# Fail reasons :` 分原因计数块（从每行 `error` 串聚合，HTTP 4xx 等归并、按频次降序）。为此每份 record 再加三个顶层键：`rollout_failures`/`judge_failures`（失败按 `error=="source rollout failed"` 分流为 rollout / judge 两类）与 `failure_reasons`（`se._tally_failure_reasons(results)` 产出的 `{reason: count}`）；多跑 pooled 记录跨 run 求和/合并（`self_eval.py` 已处理）。全为 `.get` 白名单式，老/部分记录省略对应行不报错。
7. **多跑求均值 `--runs N` + 失败补跑**：`for k` 循环各产 `run_k/` + `se._aggregate_runs`/`_sum_runs_usage`/`_sum_runs_timing` 池化。非 succeeded 的 run 走**自实现的 `auto_redo_run`**（`redo_rollout.py` 拒收专属 bench，故不能复用它）——照 `summhay_run.py` 范例：`order={item_id:i}` 记原序；循环 1..`MAX_REDO_ROUNDS`（**默认 0 = 不补跑**；设 >0 才开，LIFBench 用 `--max-redo-rounds N`）里 `compute_failed_ids`（rollout != succeeded **或** 判分 != succeeded），**只重跑失败子集**、成功样本按 item_id 逐字节复用、`merged` 按原序合并后**整份重打分**，全成功即 break。每轮写独立 `redo<N>/`（rollout 子进度 `total=失败数`、判分 `total=全量`）。⚠️**对齐口径铁律**：补跑必须用**原始对榜解码温度**（如官方 greedy=0.0），**不是**被改过的默认温度——否则补跑样本与主体不同分布，榜单可比性作废（LIFBench 默认温度虽改 1.0，补那 24 条仍固定 `--temperature 0.0`）。

单测须覆盖：usage 汇总 + 缺失容忍、partial 分类、footer 含本 bench 分数键、多跑池化。
以上 7 项属全局约定（用户显式授权），会让专属 bench record/产物多出这些块（对其他
bench 非逐字节等价，属预期）；对 `self_eval.py` 的新增按「先审后改」处理。
