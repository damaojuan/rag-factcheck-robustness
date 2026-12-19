"""Reproduce local retrieval, threshold selection and Protocol A inputs only."""

import os
import subprocess
import sys
from src.data.check_covid import ROOT


def run(stage, *args):
    subprocess.run([sys.executable, "-u", "-m", stage, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        PYTHONUTF8="1",
        HF_HOME=str(ROOT / ".cache/huggingface"),
        MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
    )
    for split in ["dev", "test"]:
        run(
            "src.retrieval.bm25_retriever",
            "--split",
            split,
            "--config",
            "configs/bm25_top50.json",
            "--output",
            "results/phase2/retrieval",
        )
    for stage in [
        "src.retrieval.dense_retriever",
        "src.retrieval.hybrid_retriever",
        "src.rerank.bge_reranker",
        "src.eval.noise_injection",
        "src.analysis.threshold_plot",
        "src.eval.llm_evaluator",
    ]:
        run(stage)
        if stage == "src.rerank.bge_reranker":
            run(stage, "--source", "dense")
