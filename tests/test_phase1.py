"""Offline checks for the Phase 1 outputs using the original test annotations."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data.check_covid import RAW, ROOT, PROCESSED, read_claims
from src.retrieval.bm25_retriever import evaluate


def read(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


class PhaseOne(unittest.TestCase):
    def test_missing_or_invalid_reference_logs_and_stops(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for evidence in ([], [{"sent_index": -1, "type": "PRIMARY"}], [{}]):
                row = dict(id="a", claim="abc", label="REFUTE", cord_id="d",
                           is_auth=False, evidence_set=evidence)
                path.write_text(json.dumps(row), encoding="utf-8")
                with self.assertLogs(level="ERROR") as logs:
                    with self.assertRaises((ValueError, KeyError)):
                        read_claims(path, {"d": {"abstract": ["x"]}})
                self.assertIn("bad.json:1", logs.output[0])

    def test_partial_recall(self):
        a, b = (dict(cord_id=d, sent_index=0) for d in ("a", "b"))
        rows = [dict(claim_id="1", gold_evidence=[a, b], candidates=[a]),
                dict(claim_id="2", gold_evidence=[a], candidates=[b])]
        scores = evaluate(rows, [1])["@1"]
        self.assertEqual(scores["recall"], 1 / 3)
        self.assertEqual(scores["macro_recall"], 0.25)
        self.assertEqual(scores["hit_rate"], 0.5)
        self.assertEqual(scores["full_recall_rate"], 0)

    def test_files_against_raw(self):
        docs = read(RAW / "corpus.json")
        self.assertEqual(docs, read(PROCESSED / "corpus.jsonl"))
        sentences = {(d["cord_id"], i): text for d in docs for i, text in enumerate(d["abstract"])}
        self.assertEqual(len(sentences), 3459)
        self.assertEqual(read(PROCESSED / "sentences.jsonl"), [
            dict(cord_id=doc, sent_index=i, text=text) for (doc, i), text in sentences.items()
        ])
        for split, n in (("train", 1068), ("dev", 207), ("test", 229)):
            source = [x for kind in ("composed", "extracted")
                      for x in read(RAW / split / f"covidCheck_{split}_{kind}.json")]
            processed = read(PROCESSED / f"{split}.jsonl")
            self.assertEqual(len(processed), n)
            for r, p in zip(source, processed, strict=True):
                self.assertEqual((r["id"], r["claim"].strip(), r["label"]),
                                 (p["claim_id"], p["claim"], p["label"]))
                self.assertEqual(p["gold_evidence"], [
                    dict(e, cord_id=r["cord_id"], text=sentences[r["cord_id"], e["sent_index"]])
                    for e in r["evidence_set"]
                ])

    def test_ranking_and_counts(self):
        out = ROOT / "results/retrieval"
        metrics = json.loads((out / "bm25_metrics.json").read_text(encoding="utf-8"))["all"]
        docs = {d["cord_id"]: d["abstract"] for d in read(RAW / "corpus.json")}
        raw = {x["id"]: x for f in (RAW / "test").glob("*.json") for x in read(f)}
        rows = read(out / "bm25_top10.jsonl")
        self.assertCountEqual(raw.keys(), [r["claim_id"] for r in rows])
        hits, matches, labels = Counter(), Counter(), defaultdict(Counter)
        rankings = {}
        total = 0
        for row in rows:
            r = raw[row["claim_id"]]
            text = r["claim"].strip()
            labels[text][r["label"]] += 1
            candidates = row["candidates"]
            self.assertEqual(rankings.setdefault(text, candidates), candidates)
            self.assertEqual([c["rank"] for c in candidates], list(range(1, 11)))
            self.assertEqual(len({(c["cord_id"], c["sent_index"]) for c in candidates}), 10)
            scores = [c["score"] for c in candidates]
            self.assertTrue(all(map(math.isfinite, scores)))
            self.assertEqual(scores, sorted(scores, reverse=True))
            for c in candidates:
                self.assertEqual(c["text"], docs[c["cord_id"]][c["sent_index"]])
            total += len(r["evidence_set"])
            for k in (1, 3, 5, 10):
                count = sum(c["cord_id"] == r["cord_id"] and c["sent_index"] == e["sent_index"]
                            for c in candidates[:k] for e in r["evidence_set"])
                hits[k] += count > 0
                matches[k] += count
        self.assertEqual(total, 324)
        self.assertEqual(sum(max(bucket.values()) for bucket in labels.values()), 153)
        for k in matches:
            self.assertEqual(metrics[f"@{k}"]["recall"], matches[k] / total)
            self.assertEqual(metrics[f"@{k}"]["hit_rate"], hits[k] / len(raw))
        print("Independent counts:", total, dict(matches), dict(hits))


if __name__ == "__main__":
    unittest.main()
