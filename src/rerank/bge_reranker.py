"""Cross-encoder scoring, reranking and dev-only evidence threshold calibration."""

import os
import argparse

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.retrieval.common import (
    MODELS,
    OUT,
    SPLITS,
    compare,
    dump,
    get_titles,
    key,
    passage,
    path_for,
    read,
    require,
    save,
    table,
    write_jsonl,
)
from src.retrieval.download_models import PINS

NAME = "bge-reranker-v2-m3"


def calibration_file(source):
    require(source in ("dense", "hybrid"), "unknown pool")
    return OUT / ("dense_threshold_dev.json" if source == "dense" else "threshold_dev.json")


class Reranker:
    def __init__(self):
        torch.manual_seed(42)
        self.tok = AutoTokenizer.from_pretrained(MODELS / NAME, local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                MODELS / NAME, torch_dtype=torch.float16, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        self.titles = get_titles()

    @torch.inference_mode()
    def scores(self, rows, batch=64):
        # Cache identical claim/passage pairs across different label annotations.
        pairs = {
            (r["claim"], key(s)): passage(s, self.titles) for r in rows for s in r["candidates"]
        }
        ordered = sorted(pairs, key=lambda x: len(x[0]) + len(pairs[x]))
        result = {}
        for start in range(0, len(ordered), batch):
            ids = ordered[start : start + batch]
            inp = self.tok(
                [i[0] for i in ids],
                [pairs[i] for i in ids],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to("cuda")
            logits = self.model(**inp).logits.view(-1).float()
            require(torch.isfinite(logits).all().item(), "non-finite logits")
            result.update(zip(ids, zip(logits.tolist(), logits.sigmoid().tolist()), strict=True))
        print("scored unique pairs:", len(result), flush=True)
        return result

    def rerank(self, rows, source="hybrid"):
        scores = self.scores(rows)
        out = []
        for row in rows:
            pool = []
            for s in row["candidates"]:
                logit, score = scores[row["claim"], key(s)]
                pool.append(
                    dict(s, dense_rank=s["rank"], dense_score=s["score"], logit=logit, score=score)
                    if source == "dense"
                    else dict(
                        s, hybrid_rank=s["rank"], rrf_score=s["score"], logit=logit, score=score
                    )
                )
            pool.sort(key=lambda s: -s["logit"])
            out.append(dict(row, candidates=[dict(s, rank=i) for i, s in enumerate(pool, 1)]))
        return out


def operating_point(rows, threshold):
    kept = hits = n_gold = empty = 0
    for row in rows:
        gold = set(map(key, row["gold_evidence"]))
        selected = {key(s) for s in row["candidates"][:10] if s["score"] >= threshold}
        kept += len(selected)
        hits += len(gold & selected)
        n_gold += len(gold)
        empty += not selected
    return dict(
        threshold=threshold,
        kept=kept,
        matched=hits,
        empty=empty,
        precision=hits / kept if kept else 0,
        recall=hits / n_gold,
        f1=2 * hits / (kept + n_gold),
    )


def calibrate(rows, source="hybrid"):
    require(
        len(rows) == 207 and all(r["split"] == "dev" for r in rows), "calibration requires dev only"
    )
    grid = sorted(
        {i / 100 for i in range(101)} | {0.0001, 0.0005, 0.001, 0.002, 0.005, 0.995, 0.999}
    )
    scan = [operating_point(rows, t) for t in grid]
    best = max(scan, key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    viable = [p for p in scan if p["matched"] >= 0.90 * scan[0]["matched"]]
    recommended = max(viable, key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    table(
        OUT / ("dense_threshold_scan_dev.csv" if source == "dense" else "threshold_scan_dev.csv"),
        scan,
    )
    dump(
        calibration_file(source),
        dict(
            split="dev",
            source=source,
            n=len(rows),
            top_k=10,
            model=NAME,
            revision=PINS[NAME],
            criterion="max micro evidence F1, then recall, then lower threshold",
            best=best,
            minimum_relative_recall=0.90,
            recommended=recommended,
        ),
    )
    print("dev baseline", scan[0], "best", best, "recommended", recommended, flush=True)


def cutoff(source="hybrid"):
    cfg = json.loads(calibration_file(source).read_text(encoding="utf-8"))
    require(cfg["split"] == "dev" and cfg["revision"] == PINS[NAME], "invalid threshold source")
    return cfg["recommended"]["threshold"]


def filter_rows(rows, split, source="hybrid"):
    threshold = cutoff(source)
    write_jsonl(
        path_for("dense_filtered" if source == "dense" else "filtered", split, 10),
        [
            dict(
                r,
                threshold=threshold,
                candidates=[s for s in r["candidates"][:10] if s["score"] >= threshold],
            )
            for r in rows
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["hybrid", "dense"], default="hybrid")
    source = parser.parse_args().source
    method = "dense_rerank" if source == "dense" else "rerank"
    model = Reranker()
    for split in SPLITS:  # dev first, freeze threshold before loading test
        rows = model.rerank(read(path_for(source, split)), source)
        save(
            method,
            split,
            rows,
            source=source,
            model=NAME,
            revision=PINS[NAME],
            max_length=512,
            score="sigmoid(logit)",
            input="claim vs title + space + sentence",
            seed=42,
        )
        for k in (5, 10):
            write_jsonl(
                path_for(method, split, k),
                [dict(r, candidates=r["candidates"][:k]) for r in rows],
            )
        if split == "dev":
            calibrate(rows, source)
        filter_rows(rows, split, source)
    compare()


if __name__ == "__main__":
    main()
