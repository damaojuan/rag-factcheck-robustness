"""Shared Phase 2 output layout and exact sentence evaluation."""

import csv
import json

from src.data.check_covid import PROCESSED, ROOT, records, require
from src.data.prepare_data import write_jsonl
from src.retrieval.bm25_retriever import evaluate, key

OUT = ROOT / "results/phase2"
RET = OUT / "retrieval"
MODELS = ROOT / "models"
K = [1, 3, 5, 10, 50]
SPLITS = ("dev", "test")


def read(path):
    return [row for _, row in records(path)]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prefix(name, split):
    return name if split == "test" else f"{name}_{split}"


def path_for(name, split, k=50):
    return RET / f"{prefix(name, split)}_top{k}.jsonl"


def save(name, split, rows, **settings):
    expected = read(PROCESSED / f"{split}.jsonl")
    require(len(rows) == len(expected), f"wrong {split} count")
    for row, ref in zip(rows, expected, strict=True):
        require(all(row.get(k) == v for k, v in ref.items()), "claim mismatch")
        c = row["candidates"]
        require(len(c) == len(set(map(key, c))) == 50, "invalid candidate pool")
        require([x["rank"] for x in c] == list(range(1, 51)), "invalid ranks")
    RET.mkdir(parents=True, exist_ok=True)
    write_jsonl(path_for(name, split), rows)
    groups = {
        "all": rows,
        "support_refute": [r for r in rows if r["label"] != "NOTENOUGHINFO"],
        "nei": [r for r in rows if r["label"] == "NOTENOUGHINFO"],
    }
    results = {group: evaluate(part, K) for group, part in groups.items()}
    dump(
        RET / f"{prefix(name, split)}_metrics.json",
        dict(results, split=split, config=settings, primary_only=evaluate(rows, K, True)),
    )
    print(name, split, {k: round(results["all"][f"@{k}"]["recall"], 4) for k in K}, flush=True)


def passage(s, titles):
    return titles[s["cord_id"]] + " " + s["text"]


def get_titles():
    return {d["cord_id"]: d["title"] for d in read(PROCESSED / "corpus.jsonl")}


def compare():
    methods = ["bm25", "dense", "hybrid", "rerank"]
    if all((RET / f"{prefix('dense_rerank', s)}_metrics.json").exists() for s in SPLITS):
        methods.append("dense_rerank")
    rows = []
    for split in SPLITS:
        for group in ("all", "support_refute", "nei", "primary_only"):
            for method in methods:
                data = json.loads((RET / f"{prefix(method, split)}_metrics.json").read_text())[
                    group
                ]
                row = dict(
                    split=split,
                    group=group,
                    method=method,
                    n=data["claims"],
                    refs=data["gold_sentences"],
                )
                for metric in ("recall", "hit_rate"):
                    for k in K:
                        row[f"{metric}@{k}"] = data[f"@{k}"][metric]
                rows.append(row)
    table(OUT / "comparison.csv", rows)
