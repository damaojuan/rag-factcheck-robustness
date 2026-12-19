"""Global sentence retrieval. Only claim text and corpus sentence text enter BM25."""
import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import random
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.check_covid import LABELS, PROCESSED, ROOT, SPLITS, records, require
from src.data.prepare_data import write_jsonl

TOKEN = re.compile(r"[^\W_]+")


def tokenize(text):
    return TOKEN.findall(text.casefold())


def key(item):
    return item["cord_id"], item["sent_index"]


class SentenceBM25:
    def __init__(self, sentences, config):
        self.sentences = sentences
        tokens = [tokenize(s["text"]) for s in sentences]
        for s, words in zip(sentences, tokens):
            if not words:
                logging.warning("Sentence %s has no tokens, kept in index", key(s))
        self.index = BM25Okapi(tokens, k1=config["k1"], b=config["b"], epsilon=config["epsilon"])

    def search(self, claim, k):
        tokens = tokenize(claim)
        require(tokens, f"query has no tokens: {claim!r}")
        scores = self.index.get_scores(tokens)
        # Equal scores retain the original corpus order.
        indices = np.argsort(-scores, kind="stable")[:k]
        return [
            dict(self.sentences[i], rank=rank, score=float(scores[i]))
            for rank, i in enumerate(indices, 1)
        ]


def evaluate(rows, cutoffs, primary_only=False):
    """Micro and macro recall, any-hit and complete evidence coverage by query."""
    pairs = []
    for row in rows:
        gold = {key(e) for e in row["gold_evidence"] if not primary_only or e["type"] == "PRIMARY"}
        require(gold, f"{row['claim_id']}: empty gold set")
        pairs.append((gold, [key(c) for c in row["candidates"]]))
    total = sum(len(gold) for gold, _ in pairs)
    require(total, "empty evaluation set")
    metrics = {"claims": len(pairs), "gold_sentences": total}
    for k in cutoffs:
        hits = [len(gold.intersection(ranked[:k])) for gold, ranked in pairs]
        sizes = [len(gold) for gold, _ in pairs]
        metrics[f"@{k}"] = {
            "matched_sentences": sum(hits),
            "recall": sum(hits) / total,
            "macro_recall": sum(h / n for h, n in zip(hits, sizes)) / len(pairs),
            "claims_hit": sum(h > 0 for h in hits),
            "hit_rate": sum(h > 0 for h in hits) / len(pairs),
            "full_recall_rate": sum(h == n for h, n in zip(hits, sizes)) / len(pairs),
        }
    return metrics


def run(data, split, output, config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    cutoffs = config["cutoffs"]
    require(cutoffs and all(type(k) is int and k > 0 for k in cutoffs), "invalid cutoffs")
    k = max(cutoffs)
    sentences = [s for _, s in records(data / "sentences.jsonl")]
    corpus = {key(s): s["text"] for s in sentences}
    require(len(corpus) == len(sentences) >= k, "duplicate sentence IDs or corpus too small")
    retriever = SentenceBM25(sentences, config)
    rows, seen = [], set()
    for where, row in records(data / f"{split}.jsonl"):
        try:
            require(row["claim_id"] not in seen, "duplicate claim_id")
            seen.add(row["claim_id"])
            require(row["label"] in LABELS and row["split"] == split, "invalid label/split")
            evidence = row["gold_evidence"]
            require(evidence and len({key(e) for e in evidence}) == len(evidence), "invalid gold")
            for e in evidence:
                require(corpus[key(e)] == e["text"], f"gold text mismatch for {key(e)}")
            candidates = retriever.search(row["claim"], k)
            rows.append(dict(row, candidates=candidates))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            logging.error("%s: invalid record: %s", where, error)
            raise
    groups = {
        "all": rows,
        "support_refute": [r for r in rows if r["label"] != "NOTENOUGHINFO"],
        "nei": [r for r in rows if r["label"] == "NOTENOUGHINFO"],
    }
    summary = {
        "split": split, "corpus_size": len(sentences), "config": config,
        "tokenizer": f"casefold + {TOKEN.pattern}", "rank_bm25": version("rank-bm25"),
        "numpy": np.__version__,
        **{name: evaluate(part, cutoffs) for name, part in groups.items() if part},
        "primary_only": evaluate(rows, cutoffs, primary_only=True),
    }
    output.mkdir(parents=True, exist_ok=True)
    prefix = "bm25" if split == "test" else f"bm25_{split}"
    write_jsonl(output / f"{prefix}_top{k}.jsonl", rows)
    path = output / f"{prefix}_metrics.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    for name in (*groups, "primary_only"):
        if name not in summary:
            continue
        metrics = summary[name]
        print(f"{name}: {metrics['claims']} claims / {metrics['gold_sentences']} gold references")
        for cutoff in cutoffs:
            m = metrics[f"@{cutoff}"]
            print(f"@{cutoff:2}  matched={m['matched_sentences']:3}  recall={m['recall']:.2%}  "
                  f"macro={m['macro_recall']:.2%}  hits={m['claims_hit']:3}  "
                  f"hit_rate={m['hit_rate']:.2%}  full={m['full_recall_rate']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=PROCESSED)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--output", type=Path, default=ROOT / "results/retrieval")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bm25.json")
    args = parser.parse_args()
    run(args.data, args.split, args.output, json.loads(args.config.read_text(encoding="utf-8")))
