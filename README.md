<h1 align="center">
  <img src="docs/figures/mark.svg" width="36" height="36" alt="" />
  RAG 事实核验
</h1>

<p align="center">
  <strong>RAG Fact-Checking Robustness</strong><br>
  找回更多证据，核验就更准吗？
</p>

<p align="center">
  <a href="#实验结果">实验结果</a> ·
  <a href="#快速复现">快速复现</a> ·
  <a href="benchmarks/README.md">数据表</a> ·
  <a href="docs/reproduction.md">评测口径</a>
</p>

<picture>
  <source media="(max-width: 620px)" srcset="docs/figures/overview-mobile.svg">
  <img width="100%" src="docs/figures/overview.svg" alt="Hybrid 经 BGE 重排后，Recall@10 从 37.35% 提高到 50.62%。229 条记录中，114 条都答对、81 条都答错，17 条由错变对、17 条由对变错。两组准确率均为 57.21%。">
</picture>

在 Check-COVID 的 **229 条测试记录**上，我们对比了同一批候选句经 BGE 重排前后的核验结果。DeepSeek 每次读取排名前 10 的句子，重排后在支持和反驳类上合计多答对 4 条，在证据不足类上少答对 4 条。[查看配对统计](benchmarks/paired_changes.csv)

## 实验结果

- **重排提高了支持与反驳子集的得分。** 在固定的 153 条记录上，两类 Macro-F1 从 83.02% 升至 84.91%。全量三类 Macro-F1 从 55.99% 降至 55.05%。
- **证据不足类对噪声最敏感。** 在 76 条此类记录中，加入 5 条篇外高相似句后，模型明确判为支持或反驳的记录从 10 条增至 25 条。
- **固定阈值会误删反驳证据。** 用开发集选出的阈值 0.03 过滤标准句后，5 条反驳记录失去了全部证据。

<details>
<summary><strong>01　检索与重排</strong>　五种方案对比</summary>

从 347 篇摘要的 3,459 句中检索。**Recall@10** 按 324 个标注句引用微平均，**Hit@10** 按 229 条声明记录计算至少命中一句的比例。每个引用按文献 ID 和句序精确匹配。

| 检索方案 | Recall@10 | Hit@10 |
|---|---:|---:|
| BM25 | 21.60% | 27.95% |
| Dense | 46.30% | 54.59% |
| Hybrid（BM25 + Dense，RRF 融合） | 37.35% | 44.54% |
| Hybrid + BGE 重排 | 50.62% | 60.26% |
| Dense + BGE 重排 | **52.47%** | **60.70%** |

Dense + BGE 在测试集的检索分数最高，在验证集的 Recall@10 为 50.57%，略低于 Hybrid + BGE 的 50.96%。端到端实验沿用 Hybrid 路线，未对纯 BM25、纯 Dense 或 Dense + BGE 单独调用大模型。[完整检索结果](benchmarks/retrieval.csv)

</details>

<details>
<summary><strong>02　受控噪声</strong>　加 0、2、5 条干扰句</summary>

**Protocol A** 从每题的标准证据出发，逐步混入篇外高相似句。过滤时所有句子都要达到同一相关性阈值，包括标准句。

| 干扰句 | 平均噪声比例 | 准确率 | 过滤后准确率 | Macro-F1 | 过滤后 Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Gold + 0 | 0.00% | 86.46% | 83.84% | 86.64% | 84.17% |
| Gold + 2 | 60.70% | 79.48% | 77.73% | 79.22% | 77.61% |
| Gold + 5 | 78.84% | 77.29% | 74.24% | 77.37% | 74.42% |

![三档噪声下的准确率与 Macro-F1，过滤后各档得分均降低](assets/noise_accuracy.png)

从 0 条增加到 5 条时，证据不足（NEI）的 F1 下降 14.75 个百分点，降幅最大。篇外句可能提供新信息，因此不能把所有改判都算作幻觉。

阈值 0.03 仅在 207 条开发集记录上选取。它删掉了反驳类 123 个标注句引用中的 17 个。[阈值扫描](docs/reproduction.md#阈值选择) · [按类别查看误删](benchmarks/filter_by_label.csv)

</details>

<details>
<summary><strong>03　全库核验</strong>　准确率相同，F1 呢？</summary>

**Protocol B** 从全库检索，比较 Hybrid Top-50 中的前 10 句、同一候选池重排后的前 10 句，以及重排后经过过滤的剩余句子。`deepseek-flash` 只接收声明与候选句文本，关闭思考模式，温度为 0。Gold 使用 Protocol A 的纯标准证据作为对照。

| 证据输入 | 全量 Accuracy | 全量三类 Macro-F1 | S/R Accuracy | S/R 两类 Macro-F1 |
|---|---:|---:|---:|---:|
| Gold 对照 | 86.46% | 86.64% | 86.27% | 92.61% |
| Hybrid | 57.21% | **55.99%** | 71.90% | 83.02% |
| Hybrid + BGE | 57.21% | 55.05% | 74.51% | 84.91% |
| Hybrid + BGE + Filter | 57.21% | 54.81% | **75.16%** | **85.37%** |

**全量**使用 229 条记录。**S/R 子集**按人工标签固定选取 77 条支持、76 条反驳，不按检索成败筛题。预测为 NEI 仍算错。两类与三类 Macro-F1 的平均范围不同，应在同一列内比较。

三组检索输入的 S/R 答对数依次为 110、114、115，NEI 答对数为 21、17、16。每组共答对 131 条，但错误分布不同。仅重排就改变了 37 条预测，其中 3 条从一个错误标签变为另一个错误标签。

[核验指标](benchmarks/verification.csv) · [混淆矩阵](benchmarks/confusion.csv) · [逐组变化](benchmarks/paired_changes.csv)

</details>

<details>
<summary><strong>04　错误归因</strong>　98 条错误，5 个案例</summary>

Hybrid + BGE 在全量测试集上答错 98 条。其中 **75 条（76.5%）**的预测恰好匹配同一声明在另一条记录中的人工标签。其余归为召回缺失 10 条、检索干扰 9 条、推理错误 4 条。

[归因规则](docs/reproduction.md#错误归因)用于定位问题，无法证明某一句证据导致了改判。下表摘自不同实验条件，S 为支持，R 为反驳，NEI 为证据不足。

| 类型 | 测试声明简述 | 证据与预测变化 |
|---|---|---|
| 标注冲突 | 营养状况与治疗无关 | 同一句话分别标为 R 和 NEI。过滤后两条都从 NEI 改判 R，一条纠正、一条变错。 |
| 跨队列混淆 | 武汉某医院患者以男性为主 | 标注队列有 67 男、32 女。Top-50 漏掉标准句，模型引用另一队列的 545/1,178，将 S 判成 R。 |
| 检索干扰 | 营养素与治疗可能相关 | 标准句在 Top-10 内。纯 Gold 判 S，加入候选后模型要求特定营养素与疗法的直接联系，改判 NEI。 |
| 区间推理边界 | 不同研究估计的 R₀ 在 3 到 4 之间 | 标注句给出 2.24–3.58。人工标签为 R，纯 Gold 与重排输入均判 NEI。 |
| 阈值误删反驳证据 | R₀ 约为 1.1 | 给出 2.90、2.92 的唯一标准句得分 0.0126，低于 0.03。过滤后证据为空，R 变为 NEI。 |

[案例索引与原始 ID](docs/reproduction.md#案例索引) · [错误归因统计](benchmarks/attribution.csv) · [各类证据误删统计](benchmarks/filter_by_label.csv)

</details>

## 快速复现

用 Python 3.12 即可校验公开结果表和文档链接，无需安装依赖、下载模型或配置密钥。

~~~bash
git clone https://github.com/damaojuan/rag-factcheck-robustness.git
cd rag-factcheck-robustness
python -m unittest discover -s tests -p test_public.py -v
~~~

| 想做什么 | 从这里开始 |
|---|---|
| 查看代码与数据流 | [项目结构](docs/reproduction.md#项目结构) · [检索与核验](docs/reproduction.md#检索与核验) |
| 本地复现 BM25、Dense、混合检索与重排 | [环境安装与运行命令](docs/reproduction.md#环境安装) · 无需付费 API |
| 重跑 DeepSeek 双轨评测 | [服务配置与冒烟测试](docs/reproduction.md#模型评测) · [离线复算](docs/reproduction.md#运行与复算) |

只有加上 `--live` 才会将声明与证据发送至配置的服务商，可能产生费用。公开结果来自一次配对实验，服务端模型更新后分数可能变化。

## 数据与致谢

基于 Wang 等人的 [Check-COVID](https://github.com/posuer/Check-COVID) 开展独立实验。检索与重排使用智源的 [BGE-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) 和 [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)。

> Gengyu Wang, Kate Harwood, Lawrence Chillrud, Amith Ananthram, Melanie Subbiah, Kathleen McKeown. [Check-COVID: Fact-Checking COVID-19 News Claims with Scientific Evidence](https://aclanthology.org/2023.findings-acl.888/). *Findings of ACL 2023*, 14114–14127. [DOI](https://doi.org/10.18653/v1/2023.findings-acl.888)
