# 实验图表

两张图分别回答不同的问题。第一张看模型判断是否正确，第二张看筛选后还能留下多少标注证据。

## 加入干扰句后，核验准确率如何变化？

![同一批测试记录在三种噪声水平下的准确率和 Macro-F1](noise_accuracy.png)

横轴表示每条记录加入的篇外句数，括号内是**过滤前**的平均噪声占比。比较过滤效果时，请看同一横坐标上的两条曲线。即使没有加入干扰句，过滤也会删除低分的标准句。

数据取自 [verification.csv](../benchmarks/verification.csv) 的 `all` 分组，条件为 `A0`、`A2`、`A5` 及对应的 `_filtered` 组。[生成脚本](../src/analysis/error_attribution.py)

## 提高阈值会留下多少证据？

![开发集上的相关性阈值与句级指标、空输入率](threshold_dev.png)

紫线表示 207 条开发集记录中没有留下任何候选句的比例。阈值 0.89 时句级 F1 最高，但有 116 条记录失去全部输入。实验采用满足召回约束的 0.03。

[阈值扫描表](../benchmarks/threshold_scan_dev.csv) · [选择规则](../docs/reproduction.md#阈值选择) · [生成脚本](../src/analysis/threshold_plot.py)
