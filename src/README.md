# 从一条声明跟踪到最终预测

从仓库根目录运行各模块。完整命令见[复现指南](../docs/reproduction.md)，本地检索与重排的调用顺序见 [phase2a.py](phase2a.py)。

| 要查的问题 | 代码入口 | 对照内容 |
|---|---|---|
| 标准证据是哪一句？ | [数据标准化](data/prepare_data.py) | 用 `claim_id` 在 `data/processed/test.jsonl` 中定位记录，按 `cord_id` 和 `sent_index` 匹配句子。 |
| 标准句有没有进候选池？ | [BM25](retrieval/bm25_retriever.py) · [Dense](retrieval/dense_retriever.py) · [RRF](retrieval/hybrid_retriever.py) | 对照三路 Top-50 的 `candidates`，检查文献与句序。 |
| 排名或过滤改变了什么？ | [BGE 重排](rerank/bge_reranker.py) | 比较同一记录在 `hybrid_top50.jsonl`、`rerank_top10.jsonl` 和 `filtered_top10.jsonl` 中保留的句子。 |
| 模型实际看到了哪些句子？ | [噪声注入](eval/noise_injection.py) · [模型输入](eval/llm_evaluator.py) | `cases` 选择实验条件，`messages` 构造声明及有序证据文本。 |
| 最终如何计分？ | [指标与归因](analysis/error_attribution.py) | 对照纯标准证据、全库预测与同文本的其他人工标签，按[优先级](../docs/reproduction.md#错误归因)分类。 |

检索文件位于 `results/phase2/retrieval/`，受控噪声输入位于 `results/phase2/protocol_a/`。同一声明文本可能对应多个标签，逐条对比请用 `claim_id` 对齐，避免按文本合并。
