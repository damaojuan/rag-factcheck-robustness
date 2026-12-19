"""Plot dev operating points without loading test data."""

import csv
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from src.retrieval.common import OUT


def main():
    with (OUT / "threshold_scan_dev.csv").open(encoding="utf-8-sig") as f:
        scan = list(csv.DictReader(f))
    cfg = json.loads((OUT / "threshold_dev.json").read_text(encoding="utf-8"))
    thresholds = [float(r["threshold"]) for r in scan]
    fig, ax = plt.subplots(figsize=(9.3, 4.9))
    for name, label, color in (
        ("recall", "Recall", "#2266ab"),
        ("precision", "Precision", "#188462"),
        ("f1", "Evidence F1", "#c25822"),
        ("empty", "Empty queries", "#84619a"),
    ):
        values = [100 * float(r[name]) / (cfg["n"] if name == "empty" else 1) for r in scan]
        ax.plot(thresholds, values, label=label, color=color, linewidth=2)
    for tag, label in (("recommended", "Recall constraint"), ("best", "Max F1")):
        t = cfg[tag]["threshold"]
        ax.axvline(t, color="#343b4d", linewidth=1, linestyle="--")
        ax.text(
            t + (0.012 if t < 0.5 else -0.012),
            90,
            f"{label}   {t:.2f}",
            ha="left" if t < 0.5 else "right",
            va="top",
            color="#343b4d",
        )
    ax.set(
        title="Check-COVID dev   /   207 claims   /   Hybrid + BGE top 10",
        xlabel="Minimum reranker score",
        ylabel="Percent",
        xlim=(0, 1),
        ylim=(0, 100),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_dev.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
