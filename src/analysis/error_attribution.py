"""Paired, descriptive error attribution. Categories are proxies, not causal labels."""

from collections import Counter, defaultdict
import json
from sklearn.metrics import accuracy_score, f1_score

from src.data.check_covid import LABELS, require
from src.retrieval.common import key, path_for, read, table, dump

CATEGORIES = ("recall_missing", "retrieval_interference", "reasoning_error", "benchmark_conflict")


def classify(gold_label, predicted, labels_for_text, clean_pred, pool_hit):
    require(gold_label != predicted, "attribution is only defined for mistakes")
    if predicted in labels_for_text - {gold_label}:
        return "benchmark_conflict"
    if not pool_hit:
        return "recall_missing"
    if clean_pred != gold_label:
        return "reasoning_error"
    return "retrieval_interference"


def metrics(rows, predictions, labels):
    truth = [r["label"] for r in rows]
    pred = [predictions[r["claim_id"]]["label"] for r in rows]
    per_class = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(rows),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(per_class.mean()),
        **{f"f1_{name}": float(f) for name, f in zip(labels, per_class)},
    }


def attribution(rows, preds, clean, pool):
    labels = defaultdict(set)
    for r in rows:
        labels[r["claim"]].add(r["label"])
    bad = []
    for r in rows:
        cid = r["claim_id"]
        pred = preds[cid]
        if pred["label"] == r["label"]:
            continue
        gold = set(map(key, r["gold_evidence"]))
        present = gold.intersection(map(key, pool[cid]["candidates"]))
        shown = gold.intersection(map(key, r["candidates"]))
        group = labels[r["claim"]]
        category = classify(r["label"], pred["label"], group, clean[cid]["label"], bool(present))
        bad.append(
            dict(
                claim_id=cid,
                category=category,
                claim=r["claim"],
                label=r["label"],
                prediction=pred["label"],
                clean_prediction=clean[cid]["label"],
                conflicting_group=len(group) > 1,
                group_labels="|".join(sorted(group)),
                gold_count=len(gold),
                pool_hits=len(present),
                shown_hits=len(shown),
                dropped_all=bool(present and not shown),
                empty=not r["candidates"],
                rationale=pred["rationale"],
                clean_rationale=clean[cid]["rationale"],
                gold=json.dumps(r["gold_evidence"], ensure_ascii=False),
                evidence=json.dumps(r["candidates"], ensure_ascii=False),
            )
        )
    counts = Counter(x["category"] for x in bad)
    return dict(
        errors=len(bad),
        conflicting_groups=sum(len(g) > 1 for g in labels.values()),
        errors_in_conflicting_groups=sum(r["conflicting_group"] for r in bad),
        **{k: dict(count=counts[k], share=counts[k] / len(bad) if bad else 0) for k in CATEGORIES},
    ), bad


def curve(folder, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import math

    x = [100 * summary[f"A{n}"]["all"]["noise_fraction"] for n in (0, 2, 5)]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)
    values = [
        100 * summary[f"A{n}{suffix}"]["all"][metric]
        for n in (0, 2, 5)
        for suffix in ("", "_filtered")
        for metric in ("accuracy", "macro_f1")
    ]
    lower = max(0, 5 * math.floor((min(values) - 6) / 5))
    upper = min(105, 5 * math.ceil((max(values) + 6) / 5))
    for ax, (metric, title) in zip(axes, [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
        series = [
            [100 * summary[f"A{n}{suffix}"]["all"][metric] for n in (0, 2, 5)]
            for suffix in ("", "_filtered")
        ]
        for j, (label, color, marker) in enumerate(
            [("Unfiltered", "#166198", "o"), ("BGE filter", "#bf531e", "s")]
        ):
            ax.plot(
                x,
                series[j],
                label=label,
                color=color,
                marker=marker,
                lw=2.1,
                ms=6,
                ls="--" if j else "-",
            )
            for i, value in enumerate(series[j]):
                top = value > series[1 - j][i] or (value == series[1 - j][i] and j == 0)
                ax.annotate(
                    f"{value:.2f}",
                    (x[i], value),
                    xytext=(0, 10 if top else -16),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    weight="bold",
                    fontsize=9,
                )
        ax.set_xticks(x, [f"+{n}  ({v:.1f}%)" for n, v in zip((0, 2, 5), x)])
        ax.set(title=title, xlim=(-8, 89), ylim=(lower, upper))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
        ax.tick_params(length=0, pad=6, labelsize=9)
    axes[0].set_ylabel("Score (%)")
    fig.suptitle(
        "Protocol A   /   Check-COVID   /   229 paired records", fontsize=15, weight="bold", y=0.97
    )
    fig.supxlabel("Injected sentences  (mean noise share before filtering)", fontsize=10, y=0.04)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.902),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(top=0.75, bottom=0.19, left=0.075, right=0.98, wspace=0.12)
    fig.savefig(folder / "noise_accuracy.png", dpi=180)
    plt.close(fig)


def paired_changes(data, results, folder):
    """Count corrections and regressions on the very same IDs between two conditions."""
    pairs = [
        ("A0", "A2"),
        ("A2", "A5"),
        ("A0", "A5"),
        ("A0_filtered", "A5_filtered"),
        *[(f"A{k}", f"A{k}_filtered") for k in (0, 2, 5)],
        ("B_hybrid", "B_rerank"),
        ("B_rerank", "B_filtered"),
        ("B_hybrid", "B_filtered"),
    ]
    comparisons = []
    by_label = []
    for name, rows in data.items():
        for label in LABELS:
            part = [r for r in rows if r["label"] == label]
            predicted = Counter(results[name][r["claim_id"]]["label"] for r in part)
            by_label.append(
                dict(condition=name, gold=label, n=len(part), **{k: predicted[k] for k in LABELS})
            )
    table(folder / "confusion.csv", by_label)
    for start, end in pairs:
        if start not in data or end not in data:
            continue
        for scope in ["all", "support_refute"] if start.startswith("B_") else ["all"]:
            changed = corrected = regressed = 0
            for row in data[start]:
                rid, g = row["claim_id"], row["label"]
                if scope == "support_refute" and g == "NOTENOUGHINFO":
                    continue
                a, b = results[start][rid]["label"], results[end][rid]["label"]
                changed += a != b
                corrected += a != g and b == g
                regressed += a == g and b != g
            comparisons.append(
                dict(
                    start=start,
                    end=end,
                    scope=scope,
                    prediction_changes=changed,
                    corrected=corrected,
                    regressed=regressed,
                    net_correct=corrected - regressed,
                )
            )
    if comparisons:
        table(folder / "paired_changes.csv", comparisons)


def export_tables(summary, folder):
    metric_rows, error_rows = [], []
    for name, groups in summary.items():
        for scope, values in groups.items():
            metric_rows.append(
                dict(
                    condition=name,
                    scope=scope,
                    n=values["n"],
                    correct=round(values["n"] * values["accuracy"]),
                    accuracy=values["accuracy"],
                    macro_f1=values["macro_f1"],
                    **{f"f1_{label}": values.get(f"f1_{label}") for label in LABELS},
                    noise_fraction=values.get("noise_fraction"),
                    delta_accuracy=values.get("delta_accuracy"),
                    delta_macro_f1=values.get("delta_macro_f1"),
                )
            )
            if "attribution" in values:
                attr = values["attribution"]
                for category in CATEGORIES:
                    error_rows.append(
                        dict(
                            condition=name,
                            scope=scope,
                            errors=attr["errors"],
                            category=category,
                            **attr[category],
                        )
                    )
    table(folder / "metrics.csv", metric_rows)
    if error_rows:
        table(folder / "attribution.csv", error_rows)


def report(data, results, folder):
    folder.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name, rows in data.items():
        preds = results[name]
        scores = {"all": metrics(rows, preds, LABELS)}
        if name == "A0" or name.startswith("B_"):
            sr = [r for r in rows if r["label"] != "NOTENOUGHINFO"]
            scores["support_refute"] = metrics(sr, preds, ("SUPPORT", "REFUTE"))
        if name.startswith("A"):
            scores["all"]["noise_fraction"] = sum(r["noise_fraction"] for r in rows) / len(rows)
        else:
            method = name[2:]
            source = (
                "dense"
                if method.startswith("dense")
                else ("bm25" if method == "bm25" else "hybrid")
            )
            pool = {r["claim_id"]: r for r in read(path_for(source, "test"))}
            for group, subset in (("all", rows), ("support_refute", sr)):
                breakdown, bad = attribution(subset, preds, results["A0"], pool)
                scores[group]["attribution"] = breakdown
                if bad:
                    table(folder / f"{name}_{group}_badcases.csv", bad)
                    examples = [
                        x
                        for category in CATEGORIES
                        for x in [r for r in bad if r["category"] == category][:3]
                    ]
                    table(folder / f"{name}_{group}_examples.csv", examples)
        summary[name] = scores
    if "A5_filtered" in data:
        for n in (0, 2, 5):
            raw = summary[f"A{n}"]["all"]
            filtered = summary[f"A{n}_filtered"]["all"]
            for metric in ("accuracy", "macro_f1"):
                filtered[f"delta_{metric}"] = filtered[metric] - raw[metric]
        curve(folder, summary)
    export_tables(summary, folder)
    paired_changes(data, results, folder)
    dump(folder / "metrics.json", summary)
    print("Report written to", folder)


def rebuild(folder):
    """Re-score the default A/B run offline. No API client and no access to secrets."""
    import math
    from src.eval.llm_evaluator import (
        DEFAULT_METHODS,
        cases,
        messages,
        digest,
        parse,
        SYSTEM,
        SCHEMA,
    )

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    require(digest(config)[:16] == folder.name, "experiment identifier mismatch")
    require(
        config["system_hash"] == digest(SYSTEM) and config["schema_hash"] == digest(SCHEMA),
        "prompt or schema has changed",
    )
    data = cases("both", DEFAULT_METHODS)
    all_preds = read(folder / "predictions.jsonl")
    lookup = {}
    live = {}
    for p in all_preds:
        uid = (p["condition"], p["claim_id"], p["input_hash"])
        require(uid not in lookup, f"duplicate result {uid[:2]}")
        require(p["thinking"] == config["thinking"], "thinking mode mismatch")
        parse(json.dumps(dict(label=p["label"], rationale=p["rationale"])))
        if p["reused"]:
            original = live[p["input_hash"]]
            require(all(p[k] == original[k] for k in ["label", "rationale"]), "inconsistent cache")
            require(p["usage"]["total_tokens"] == 0 and p["latency_ms"] == 0, "nonzero cache usage")
        else:
            require(p["input_hash"] not in live, "duplicate API response")
            live[p["input_hash"]] = p
        lookup[uid] = p
    results = {}
    needed = set()
    for name, rows in data.items():
        results[name] = {}
        for r in rows:
            h = digest([config["model"], config["mode"], config["thinking"], messages(r)])
            uid = (name, r["claim_id"], h)
            require(uid in lookup, f"missing or stale result: {uid[:2]}")
            results[name][r["claim_id"]] = lookup[uid]
            needed.add(h)
    dest = folder / ("report_both_" + "-".join(DEFAULT_METHODS))
    report(data, results, dest)
    smoke_file = folder / "smoke.json"
    smoke = (
        json.loads(smoke_file.read_text(encoding="utf-8"))["results"] if smoke_file.exists() else []
    )
    smoke_hashes = {r["input_hash"] for r in smoke}
    invalid = read(folder / "invalid.jsonl") if (folder / "invalid.jsonl").exists() else []
    runtime = (
        read(folder / "full_run_times.jsonl") if (folder / "full_run_times.jsonl").exists() else []
    )

    def totals(rows):
        stats = dict(
            responses=len(rows), latency_s=round(math.fsum(r["latency_ms"] for r in rows) / 1000, 4)
        )
        for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
            counts = [r["usage"][field] for r in rows]
            stats[field] = None if None in counts else sum(counts)
        return stats

    valid = [p for h, p in live.items() if h in needed]
    bad = [p for p in invalid if p["input_hash"] in needed]
    prior = [p for p in valid if p["input_hash"] in smoke_hashes]
    additional = [p for p in valid if p["input_hash"] not in smoke_hashes]
    usage = dict(
        config=config,
        judgments=sum(map(len, results.values())),
        distinct_inputs=len(needed),
        reused_in_conditions=sum(p["reused"] for group in results.values() for p in group.values()),
        cached_smoke=totals(prior),
        additional_valid=totals(additional),
        invalid=totals(bad),
        incremental_including_invalid=totals(additional + bad),
        overall_including_invalid=totals(valid + bad),
        full_run_wall_seconds=round(math.fsum(r["seconds"] for r in runtime), 3)
        if runtime
        else None,
        runs=runtime,
        finish_reasons=dict(Counter(r["finish_reason"] for r in valid)),
        models=dict(Counter(r["actual_model"] for r in valid)),
        nonempty_reasoning=sum(bool(p["reasoning_content_chars"]) for p in valid),
    )
    dump(dest / "usage.json", usage)
    return dest


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Offline audit and report from completed A/B predictions"
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    rebuild(parser.parse_args().run_dir)
