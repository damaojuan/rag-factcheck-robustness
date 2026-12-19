# BM25 检索配置

| 配置 | 使用场景 | 返回句数 |
|---|---|---:|
| [bm25.json](bm25.json) | 单独运行 CPU 基线，默认检索测试集 | 10 |
| [bm25_top50.json](bm25_top50.json) | [本地流水线](../src/phase2a.py) 在 dev 和 test 上为混合检索提供候选 | 50 |

两份配置的打分参数相同。`k1` 控制词频饱和，`b` 控制句长归一化，`epsilon` 用于调整负 IDF。`cutoffs` 指定评测位置，最大值也决定保存的候选数。得分相同的句子按原始句库顺序排列。

完成[数据准备](../docs/reproduction.md#环境安装)后，从仓库根目录运行以下命令，即可单独检查开发集的 Top-50 召回率。

~~~bash
python -m src.retrieval.bm25_retriever --split dev --config configs/bm25_top50.json --output results/bm25_check
~~~

候选和指标分别写入 `bm25_dev_top50.jsonl` 与 `bm25_dev_metrics.json`。同一输出目录下，同一划分的指标文件名不含 K，比较自定义配置时请使用不同的 `--output` 目录。
