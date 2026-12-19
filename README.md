# RAG 检索噪声与事实核验

**找回更多人工标注的证据，能让模型多答对多少题？** 在 Check-COVID 的 229 条测试记录上，BGE 重排让 Top-10 多命中 43 个标注句引用。DeepSeek 纠正了 17 条原先的错误，也新增了 17 条错误，全量准确率仍为 57.21%。

本项目把新闻声明与科学摘要配对，跟踪证据从全库检索、重排、阈值过滤到模型判断的变化。两组实验分别测量**保留标准证据时，模型能承受多少干扰**，以及**让系统自己检索时，错误发生在哪个环节**。

[实验数据表](benchmarks/README.md) · [复现与评测口径](docs/reproduction.md) · [典型案例](#典型案例) · [快速复现](#快速复现)

## 核心发现

- **重排提高了召回，在可判定子集上也有收益。** 对同一个 Hybrid Top-50 候选池重排，全量 Recall@10 从 37.35% 提升至 50.62%。固定的 153 条 Support/Refute 记录上，两类 Macro-F1 从 83.02% 提升至 84.91%。全量三类 Macro-F1 则下降了 0.94 个百分点。
- **证据不足（NEI）最容易被额外上下文改变。** 加入 5 条篇外高相似句后，76 条 NEI 中被判为支持或反驳的数量从 10 增至 25。NEI F1 下降 14.75 个百分点，超过另外两类。部分篇外句可能提供新信息，因此不能直接把这些变化都算作幻觉。
- **标注冲突和证据误删会抵消收益。** Hybrid + BGE 的 98 条全量错误中，75 条（76.5%）预测恰好匹配同一声明的另一种人工标签。固定阈值 0.03 在纯标准证据上删掉了 123 个反驳类标注引用中的 17 个，5 条反驳记录因此失去全部证据。

### 检索与重排

从 347 篇摘要的 3,459 句中检索。**Recall@10** 按 324 个标注句引用微平均，**Hit@10** 按 229 条声明记录计算至少命中一句的比例。每个引用按文献 ID 和句序精确匹配。

| 检索方案 | Recall@10 | Hit@10 |
|---|---:|---:|
| BM25 | 21.60% | 27.95% |
| Dense | 46.30% | 54.59% |
| Hybrid（BM25 + Dense，RRF 融合） | 37.35% | 44.54% |
| Hybrid + BGE 重排 | 50.62% | 60.26% |
| Dense + BGE 重排 | **52.47%** | **60.70%** |

Dense + BGE 在测试集的检索分数最高，在验证集的 Recall@10 为 50.57%，略低于 Hybrid + BGE 的 50.96%。端到端实验沿用 Hybrid 路线，未对纯 BM25、纯 Dense 或 Dense + BGE 单独调用大模型。[完整检索结果](benchmarks/retrieval.csv)

### DeepSeek 核验

使用 `deepseek-flash`，关闭思考模式，温度为 0。以下为一次运行的配对结果，各组按相同的记录 ID 对齐。S/R 子集仅根据人工标签排除 76 条 NEI，保留 77 条 Support、76 条 Refute，不按检索成败筛题。子集上的 NEI 预测仍算错，Macro-F1 只平均 Support 和 Refute 两类。

**Protocol A · 受控噪声。** 每题保留标准证据，依次混入 0、2、5 条篇外高相似句。过滤时所有句子接受同一阈值判断，包括标准句。

| 每题加入的句数 | 平均噪声比例 | Accuracy | 过滤后 Accuracy | Macro-F1 | 过滤后 Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Gold + 0 | 0.00% | 86.46% | 83.84% | 86.64% | 84.17% |
| Gold + 2 | 60.70% | 79.48% | 77.73% | 79.22% | 77.61% |
| Gold + 5 | 78.84% | 77.29% | 74.24% | 77.37% | 74.42% |

![受控噪声实验中加入 0、2、5 条篇外句时的准确率和 Macro-F1 曲线，过滤后三档得分均降低](assets/noise_accuracy.png)

**Protocol B · 全库端到端核验。** 模型只看到声明与候选句文本。Gold 使用上表未过滤的纯标准证据作为对照。

| 证据输入 | 全量 Accuracy | 全量三类 Macro-F1 | S/R Accuracy | S/R 两类 Macro-F1 |
|---|---:|---:|---:|---:|
| Gold 对照 | 86.46% | 86.64% | 86.27% | 92.61% |
| Hybrid | 57.21% | **55.99%** | 71.90% | 83.02% |
| Hybrid + BGE | 57.21% | 55.05% | 74.51% | 84.91% |
| Hybrid + BGE + Filter | 57.21% | 54.81% | **75.16%** | **85.37%** |

为什么三组准确率相同？S/R 答对数依次为 110、114、115，NEI 答对数则为 21、17、16。每组总计都答对 131 条。过滤只改变了两条预测，恰好对应同一句话的两个不同标签。[核验指标](benchmarks/verification.csv) · [混淆矩阵](benchmarks/confusion.csv) · [逐组变化](benchmarks/paired_changes.csv)

## 典型案例

下表概括数据集中的声明与模型输出。错误类型由[归因规则](docs/reproduction.md#错误归因)判定，便于复查，不代表已证明因果关系。S 表示支持，R 表示反驳，NEI 表示证据不足。

| 类型 | 测试声明简述 | 证据与预测变化 |
|---|---|---|
| 标注冲突 | 营养状况与治疗无关 | 同一句话分别标为 R 和 NEI。过滤后两条都从 NEI 改判 R，一条纠正、一条变错。 |
| 跨队列混淆 | 武汉某医院患者以男性为主 | 标注队列有 67 男、32 女。Top-50 漏掉标准句，模型引用另一队列的 545/1,178，将 S 判成 R。 |
| 检索干扰 | 营养素与治疗可能相关 | 标准句在 Top-10 内。纯 Gold 判 S，加入候选后模型要求特定营养素与疗法的直接联系，改判 NEI。 |
| 区间推理边界 | 不同研究估计的 R₀ 在 3 到 4 之间 | 标注句给出 2.24–3.58。人工标签为 R，纯 Gold 与重排输入均判 NEI。 |
| 阈值误删反驳证据 | R₀ 约为 1.1 | 给出 2.90、2.92 的唯一标准句得分 0.0126，低于 0.03。过滤后证据为空，R 变为 NEI。 |

[案例索引与原始 ID](docs/reproduction.md#案例索引) · [错误归因统计](benchmarks/attribution.csv) · [各类证据误删统计](benchmarks/filter_by_label.csv)

## 项目结构

~~~text
assets/                 README 图表
benchmarks/             可公开的实验汇总与字段说明
configs/                BM25 参数与评测截点
docs/                   复现步骤、阈值选择与归因规则
src/
  data/                 原始数据校验与标准化
  retrieval/            BM25、Dense、RRF 与句级指标
  rerank/               BGE 重排与 dev 阈值扫描
  eval/                 噪声构造、模型调用与断点续跑
  analysis/             评测、错误归因和可视化
  phase2a.py            本地检索及重排入口
tests/                  汇总校验、单元测试与离线集成测试
~~~

## 快速复现

以下命令在仓库根目录的 PowerShell 中运行，使用 Python 3.12、Git 和 uv。只检查公开的汇总结果时，无需下载权重或配置密钥。

~~~powershell
uv venv --python 3.12 .venv
.venv\Scripts\python.exe -m unittest discover -s tests -p test_public.py -v
~~~

### 1. 拉取固定版本数据并运行 CPU 基线

~~~powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
git clone https://github.com/posuer/Check-COVID.git data/raw/Check-COVID
git -C data/raw/Check-COVID checkout --detach 3ae70f8cac4df13a3ce56878e20d8e76790e422d
.venv\Scripts\python.exe -m src.data.inspect_data
.venv\Scripts\python.exe -m src.data.prepare_data
.venv\Scripts\python.exe -m src.retrieval.bm25_retriever
~~~

### 2. 本地检索与重排，无需付费 API

本地推理使用 NVIDIA GPU。首次运行需联网下载 PyTorch 和约 3.6 GB 的 BGE 权重。实测环境为 Windows x64、RTX 5090 Laptop、PyTorch 2.8.0 + CUDA 12.8。

~~~powershell
uv pip install --python .venv\Scripts\python.exe "torch==2.8.0+cu128" --index https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements-phase2.lock
.venv\Scripts\python.exe -m src.retrieval.download_models
.venv\Scripts\python.exe -m src.phase2a
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

本地结果写入 `results/phase2/`。全套测试需要前两步的本地输出，模型调用部分使用模拟客户端。

### 3. 可选的真实 LLM 评测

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

参考运行共 2,061 条评测记录、1,198 种不同输入。模型服务更新后结果可能变化。原始数据、模型、逐条预测和密钥均保留在本地。[输出路径与离线复算](docs/reproduction.md#运行与复算)

## 数据来源与致谢

感谢 Gengyu Wang、Kate Harwood、Lawrence Chillrud、Amith Ananthram、Melanie Subbiah 和 Kathleen McKeown 公开 [Check-COVID 数据集](https://github.com/posuer/Check-COVID)。论文 [Check-COVID: Fact-Checking COVID-19 News Claims with Scientific Evidence](https://aclanthology.org/2023.findings-acl.888/) 发表于 Findings of ACL 2023，页码 14114–14127，DOI `10.18653/v1/2023.findings-acl.888`。

检索与重排使用北京智源人工智能研究院公开的 [BGE-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) 和 [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)。本仓库报告独立复现实验，沿用原数据集的标注作为评测依据。
