# 复现与评测口径

[返回项目主页](../README.md) · [公开结果索引](../benchmarks/README.md) · [项目结构](#项目结构) · [运行与复算](#运行与复算) · [阈值选择](#阈值选择) · [错误归因](#错误归因)

## 环境安装

以下命令在仓库根目录的 PowerShell 中运行，使用 Python 3.12、Git 和 uv。只检查公开的汇总结果时，无需下载权重或配置密钥。

~~~powershell
uv venv --python 3.12 .venv
.venv\Scripts\python.exe -m unittest discover -s tests -p test_public.py -v
~~~

### 数据准备与 CPU 基线

~~~powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
git clone https://github.com/posuer/Check-COVID.git data/raw/Check-COVID
git -C data/raw/Check-COVID checkout --detach 3ae70f8cac4df13a3ce56878e20d8e76790e422d
.venv\Scripts\python.exe -m src.data.inspect_data
.venv\Scripts\python.exe -m src.data.prepare_data
.venv\Scripts\python.exe -m src.retrieval.bm25_retriever
~~~

### 本地检索与重排

本地推理使用 NVIDIA GPU。首次运行需联网下载 PyTorch 和约 3.6 GB 的 BGE 权重。实测环境为 Windows x64、RTX 5090 Laptop、PyTorch 2.8.0 + CUDA 12.8。

~~~powershell
uv pip install --python .venv\Scripts\python.exe "torch==2.8.0+cu128" --index https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements-phase2.lock
.venv\Scripts\python.exe -m src.retrieval.download_models
.venv\Scripts\python.exe -m src.phase2a
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

本地结果写入 `results/phase2/`。全套测试需要前两步的本地输出，模型调用部分使用模拟客户端。

## 模型评测

复制空模板，填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `MODEL_NAME`。参考实验使用 `https://api.deepseek.com` 和 `deepseek-flash`。不加 `--live` 只检查输入数量。

~~~powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
.venv\Scripts\python.exe -m src.eval.llm_evaluator --protocol both
~~~

**以下两条命令会发送声明及证据到配置的服务商，并可能产生费用。** 建议先检查 5 条冒烟结果，再执行全量评测。同一配置复用相同输入的预测。

~~~powershell
.venv\Scripts\python.exe -m src.eval.llm_evaluator --smoke --thinking disabled --live
.venv\Scripts\python.exe -m src.eval.llm_evaluator --protocol both --thinking disabled --live
~~~

参考运行共 2,061 条评测记录、1,198 种不同输入。模型服务更新后结果可能变化。原始数据、模型、逐条预测和密钥均保留在本地。[输出路径与离线复算](#运行与复算)

## 运行与复算

模型下载脚本需要 `curl` 可执行程序，按固定版本下载权重并核查 Git blob 或 LFS 文件哈希。直接依赖见 [requirements-phase2.txt](../requirements-phase2.txt)，完整环境见 [requirements-phase2.lock](../requirements-phase2.lock)。GPU 型号、驱动和库版本可能影响浮点分数与临界排名。

| 入口 | 本地输出 | 用途 |
|---|---|---|
| `src.data.prepare_data` | `data/processed/` | train / dev / test 分别为 1,068 / 207 / 229 条，另含摘要和句库 |
| `src.retrieval.bm25_retriever` | `results/retrieval/bm25_top10.jsonl` | 仅 CPU 基线 |
| `src.phase2a` | `results/phase2/` | 两种重排、dev 阈值扫描、检索对照表、噪声注入及输入计数 |
| `src.eval.llm_evaluator` | 加 `--live` 时写入 `results/phase2/llm/<run-id>/` | 配置、逐条预测、用量与报告 |
| `src.analysis.error_attribution` | 运行目录中的 `report_both_hybrid-rerank-filtered/` | 读取默认全量实验的本地预测，复算指标、错误表与图 |

准备完数据和权重后，运行以下命令即可在本地重建检索结果。无需配置密钥。

~~~powershell
.venv\Scripts\python.exe -m src.phase2a
.venv\Scripts\python.exe -m src.eval.llm_evaluator --protocol both
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

LLM 评测默认使用 JSON Object 模式并在本地校验标签和理由。服务商须支持 Chat Completions 及所选输出格式。可用 `--mode json_schema` 切换格式，用 `--protocol A` 或 `--protocol B` 单独运行。B 会补齐 A0 对照。`--smoke` 只选 5 个不同的重排输入。只有明确加上 `--live` 才发送请求，具体命令见[环境安装](#环境安装)。

每种配置有独立的运行目录。`predictions.jsonl` 按条追加，记录输入哈希、token 和耗时。复用同一输入时，增量消耗记为零。非法响应写入 `invalid.jsonl` 后停止，尾行意外截断时将残片备份为 `.partial` 文件。修复后用同一配置重跑即可续跑。更换模型、提示或思考模式会改变实验标识。

若已完成默认双轨实验，可在本地复算，输入评测器打印的运行目录名。此命令会重写该运行的统计报告，需要原始预测与对应的本地输入文件。仅有公开汇总表时，可用主页的 `test_public.py` 命令复核算术一致性。

~~~powershell
$run = Read-Host '输入 llm 目录下的运行 ID'
.venv\Scripts\python.exe -m src.analysis.error_attribution --run-dir "results/phase2/llm/$run"
~~~

## 检索与核验

采用官方测试集，保留同一声明对应的不同证据记录。检索以声明为查询，不提供人工标签或标注文献 ID。以 `(cord_id, sent_index)` 匹配标准句，包含 PRIMARY、SUPPLEMENTARY 与 NEI 引用。

- **BM25** 直接检索句子，参数见 [Top-50 配置](../configs/bm25_top50.json)。
- **Dense** 用 BGE-large-en-v1.5 对带检索指令的查询和“标题 + 空格 + 句子”分别编码，最长 512 tokens。用归一化 CLS 向量做全库余弦排序。
- **Hybrid** 对两个 Top-50 的并集做等权 RRF。每个命中该句的检索器贡献 `1 / (60 + rank)`，排名从 1 开始。按融合得分截取 50 句。
- **BGE 重排** 将声明与带标题的句子配对，按交叉编码器的 logit 重排。`score = sigmoid(logit)` 仅用于相关性筛选，不能解释成声明为真的概率。重排不改变 Top-50 集合。

对第 i 条记录，Gᵢ 为标准句集合，Tᵢ 为前 K 个候选句。Recall@K = Σ |Gᵢ ∩ Tᵢ| / Σ |Gᵢ|。Hit@K = 至少命中一句的记录数 / 总记录数。全量的两个分母分别为 324 和 229，S/R 子集为 248 和 153。相同声明的记录分别计分，模型请求可按输入去重。

**Protocol A** 从 Hybrid Top-50 中按排名取前 5 个不同的篇外句，排除与本篇同 ID 或与已选句大小写及空白归一后重复的句子。对 `42:claim_id` 做 SHA-256 得到每题的随机种子，依次将干扰句插入标准句列表，在 0、2、5 条时保存。后一个条件保留前一个条件中已有句子的相对顺序。横轴为过滤前每题“插入句数 / 总句数”的平均值。篇外高相似句可能含有效信息。

**Protocol B** 默认比较 Hybrid 前 10 句、同池重排前 10 句以及重排后过滤的剩余句。LLM 看到声明和按序排列的句子文本，不接收标题、分数或标准标签。全量按三类 F1 等权平均。S/R 仅依人工标签筛选，仍保留可能重复的声明文本。该子集上模型仍可输出 NEI，计为对应真类的漏判。两类 Macro-F1 不包含 NEI 类自身的 F1，不能和全量三类分数直接相减来度量系统提升。

## 阈值选择

只在 dev 的 207 条记录、261 个标注引用上扫描 Hybrid 重排后的 Top-10。先要求保留未过滤时至少 90% 的命中引用，再最大化句级微平均 F1，同分时优先高召回、再选低阈值。该准则未使用 LLM 预测。

| 阈值 | 保留句数 | 命中引用 | 句级精确率 | 句级召回率 | 句级 F1 | 输入为空的记录 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2,070 | 133 | 6.43% | 50.96% | 11.41% | 0 |
| 0.03（采用） | 1,890 | 131 | 6.93% | 50.19% | 12.18% | 0 |
| 0.89（无约束最高 F1） | 334 | 44 | 13.17% | 16.86% | 14.79% | 116 |

![开发集上不同阈值的证据指标与空输入情况](../assets/threshold_dev.png)

保留得分 ≥ 0.03 的句子，保持顺序且不回填。Protocol A 同样过滤标准句，三档分别出现 22、5、2 条空输入。每档均移除 44 个标注引用。丢掉所有标准句时仍可能剩下干扰句，详见[按类统计](../benchmarks/filter_by_label.csv)。

## 错误归因

测试集有 151 种声明文本，其中 75 种对应多个标签。对每个 B 条件、每种评测范围单独统计，按以下优先级归入首个满足的类别。分母为该条件和范围内的错误总数。

1. **基准标注冲突**。预测与当前人工标签不同，恰好匹配当前范围内同文本的另一个人工标签。落在冲突组中但预测了第三类的记录继续判断。
2. **召回缺失**。初始 Top-50 中没有任何标准句。
3. **推理错误**。候选池命中，但只提供纯标准证据时 A0 也判错。
4. **检索干扰**。候选池命中且 A0 正确，当前输入判错。这一类也可能包含 Top-10 截断或过滤造成的证据丢失。

这是便于定位问题的互斥规则。命中句子未必包含充分证据，未命中也可能有同义句。不能仅凭标签变化确定模型使用了哪条证据或证明某个环节造成错误。

## 案例索引

下列 ID 可在本地 `data/processed/test.jsonl` 中查找。对照 `results/phase2/protocol_a/`、`results/phase2/retrieval/` 与运行目录下的 `predictions.jsonl` 可复查输入及预测。案例均来自参考运行，未公开完整原文、逐条模型回复或请求日志。

| 现象 | claim_id | 对照条件 |
|---|---|---|
| 营养与治疗，同文本不同标签 | `60552a9d6bc088b6d218dc6a_0`、`60552a9d6bc088b6d218dc6a_2` | B_rerank → B_filtered |
| 患者性别比例，跨队列混淆 | `60b83abaf9b9e03ea4d8e6c3_1` | A0 与 B_rerank |
| 营养素与疗法，证据可见但预测改变 | `60552a9d6bc088b6d218dc6a_1` | A0 → B_rerank |
| R₀ 区间边界 | `60a1f32df9b9e03ea4d8e677_0` | A0 与 B_rerank |
| 低分反驳句被删除 | `5f929fac04ded09dac378bbd_0` | A0 → A0_filtered |

## 项目结构

[检索参数](../configs/README.md) · [逐条追踪证据](../src/README.md) · [离线测试](../tests/README.md) · [实验图表](../assets/README.md) · [核对首页数字](../benchmarks/README.md#复核首页的重排对比)

~~~text
assets/                 实验曲线
benchmarks/             可公开的实验汇总与字段说明
configs/                BM25 参数与评测截点
docs/                   首页插图、复现步骤与评测口径
src/
  data/                 原始数据校验与标准化
  retrieval/            BM25、Dense、RRF 与句级指标
  rerank/               BGE 重排与 dev 阈值扫描
  eval/                 噪声构造、模型调用与断点续跑
  analysis/             评测、错误归因和可视化
  phase2a.py            本地检索及重排入口
tests/                  汇总校验、单元测试与离线集成测试
~~~
