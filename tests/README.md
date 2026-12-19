# 离线测试

在仓库根目录运行。刚克隆仓库时可直接运行第一组，后两组需要先生成相应的本地文件。

| 测试文件 | 前置条件 | 主要检查 |
|---|---|---|
| [test_public.py](test_public.py) | Python 标准库与仓库内的汇总表 | 从混淆矩阵复算得分，核对配对变化、阈值选择和文档链接 |
| [test_phase1.py](test_phase1.py) | 原始数据、标准化结果及 CPU 基线输出 | 核对句子引用、样本数量与 BM25 召回率 |
| [test_phase2.py](test_phase2.py) | 已安装完整依赖并运行 `src.phase2a` | 核对候选池、噪声注入、四类归因和断点续跑 |

仅检查随仓库发布的结果，无需配置密钥。

~~~bash
python -m unittest discover -s tests -p test_public.py -v
~~~

按[环境安装](../docs/reproduction.md#环境安装)完成本地检索与重排后，再运行全部测试。

~~~bash
python -m unittest discover -s tests -v
~~~

端到端测试使用模拟客户端和临时目录。通过测试可验证请求格式、缓存与计分逻辑，实际模型的回答质量仍需单独评测。
