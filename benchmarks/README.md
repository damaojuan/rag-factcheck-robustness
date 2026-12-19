# 实验结果索引

[项目主页](../README.md) · [运行与复算](../docs/reproduction.md#运行与复算)

本目录是参考运行的汇总快照。检索表覆盖 dev 和 test，核验表仅覆盖 test。CSV 使用 UTF-8，比例列为 0 到 1 的小数，空白表示该指标不适用。运行脚本只更新本地 `results/`，不会覆盖本目录。

| 公开文件 | 生成来源 | 阅读方式 |
|---|---|---|
| [retrieval.csv](retrieval.csv) | `results/phase2/comparison.csv` | 按划分、分组、检索方案查询。`n` 是记录数，`refs` 是标注句引用数。主页使用 `test / all`。 |
| [threshold_scan_dev.csv](threshold_scan_dev.csv) | `results/phase2/threshold_scan_dev.csv` | Hybrid 重排后各阈值的保留数、命中数、空输入数与句级指标。 |
| [threshold_dev.json](threshold_dev.json) | `results/phase2/threshold_dev.json` | 模型版本、无约束最优点和带召回约束的推荐点。 |
| [verification.csv](verification.csv) | 报告中的 `metrics.csv` | 各组准确率、各类 F1 和 Macro-F1。S/R 只平均两类。 |
| [confusion.csv](confusion.csv) | 报告中的同名文件 | 按真值分行、预测分列。只取真值为 Support 或 Refute 的行即可复算 S/R，保留 NEI 预测列。 |
| [attribution.csv](attribution.csv) | 报告中的同名文件 | 各组四类错误数量与占本组错误的比例。 |
| [paired_changes.csv](paired_changes.csv) | 报告中的同名文件 | 两个条件间改判、纠错、退步和净增答对数。两种错误标签之间的切换也算改判。 |
| [filter_by_label.csv](filter_by_label.csv) | 按 `protocol_a/noise*_filtered.jsonl` 的标签汇总 | 每条记录按文献和句序取标准句与保留句的交集。`no_gold_remaining` 为交集为空，`empty_inputs` 为候选列表为空。 |

## 复核首页的重排对比

1. 在 [retrieval.csv](retrieval.csv) 中选 `split=test`、`group=all`。用 `recall@10` 乘以 `refs` 并四舍五入，`hybrid` 和 `rerank` 分别命中 121 和 164 个标注引用。
2. 在 [verification.csv](verification.csv) 中选 `scope=all`。`B_hybrid` 和 `B_rerank` 的 `correct` 都是 131，分母是 229 条记录。
3. 在 [paired_changes.csv](paired_changes.csv) 中选同一方向的 `B_hybrid → B_rerank` 和 `scope=all`。37 条预测改变，其中 17 条纠正、17 条由对变错，另外 3 条换成了另一个错误标签。

因此两次都答对的有 131 − 17 = 114 条，两次都答错的有 229 − 131 − 17 = 81 条。汇总表可以核对这些总数，无法判断哪条新命中的句子改变了模型判断。

## 条件映射

- `A0`、`A2`、`A5` 分别混入 0、2、5 条篇外句。`_filtered` 表示在混入后按 dev 阈值筛选。`A0` 同时作为 B 的纯标准证据对照。
- `B_hybrid` 使用融合结果，`B_rerank` 使用融合池重排结果，`B_filtered` 在重排后再过滤。`dense_rerank` 仅做检索对照。
- `all` 为全量，`support_refute` 仅保留支持和反驳记录。检索表另含 `nei` 和只统计主要证据的 `primary_only`。

核验参考运行使用 `deepseek-flash`、`temperature=0`、`thinking=disabled`，共 9 组 × 229 条记录，去重后为 1,198 种输入。对应本地报告子目录名为 `report_both_hybrid-rerank-filtered`。公开表可复算分数及核对各条件总数，无法单独还原每条模型回复。
