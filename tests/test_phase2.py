"""Run only with local Phase 2A outputs. No external requests."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.analysis.error_attribution import classify, report
from src.eval.llm_evaluator import cases, messages, parse, run
from src.eval.noise_injection import inject
from src.retrieval.common import OUT, SPLITS, K, key, read, path_for, PROCESSED


class OfflineClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        if set(json.loads(kw["messages"][-1]["content"])) != {"claim", "evidence"}:
            raise AssertionError("Metadata leaked to prompt")
        return SimpleNamespace(
            model="offline",
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=7, total_tokens=15),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"label":"REFUTE","rationale":"offline fixture"}'
                    )
                )
            ],
        )


class TestPhase2(unittest.TestCase):
    def test_recompute_all_metrics(self):
        with (OUT / "comparison.csv").open(encoding="utf-8-sig") as f:
            matrix = {(x["split"], x["method"], x["group"]): x for x in csv.DictReader(f)}
        texts = {key(s): s["text"] for s in read(PROCESSED / "sentences.jsonl")}
        for split in SPLITS:
            for method in ("bm25", "dense", "hybrid", "rerank", "dense_rerank"):
                rows = read(path_for(method, split))
                for row in rows:
                    c = row["candidates"]
                    self.assertEqual(len(set(map(key, c))), 50)
                    self.assertEqual([s["rank"] for s in c], list(range(1, 51)))
                    self.assertEqual(
                        [s["score"] for s in c], sorted([s["score"] for s in c], reverse=True)
                    )
                    self.assertTrue(all(texts[key(s)] == s["text"] for s in c))
                for group in ("all", "support_refute"):
                    selected = [r for r in rows if group == "all" or r["label"] != "NOTENOUGHINFO"]
                    ref = matrix[split, method, group]
                    for k in K:
                        matched = [
                            sum(
                                key(g) in list(map(key, r["candidates"][:k]))
                                for g in r["gold_evidence"]
                            )
                            for r in selected
                        ]
                        self.assertAlmostEqual(
                            sum(matched) / sum(len(r["gold_evidence"]) for r in selected),
                            float(ref[f"recall@{k}"]),
                        )
                        self.assertAlmostEqual(
                            sum(bool(v) for v in matched) / len(selected),
                            float(ref[f"hit_rate@{k}"]),
                        )

    def test_threshold_and_rerank(self):
        cfg = json.loads((OUT / "threshold_dev.json").read_text())
        self.assertEqual(cfg["split"], "dev")
        with (OUT / "threshold_scan_dev.csv").open(encoding="utf-8-sig") as f:
            scan = list(csv.DictReader(f))
        optimum = max(
            (x for x in scan if int(x["matched"]) >= 0.9 * int(scan[0]["matched"])),
            key=lambda x: float(x["f1"]),
        )
        t = cfg["recommended"]["threshold"]
        self.assertEqual(t, float(optimum["threshold"]))
        for split in SPLITS:
            for hybrid, full, five, ten, filt in zip(
                read(path_for("hybrid", split)),
                read(path_for("rerank", split)),
                read(path_for("rerank", split, 5)),
                read(path_for("rerank", split, 10)),
                read(path_for("filtered", split, 10)),
                strict=True,
            ):
                self.assertEqual(
                    set(map(key, hybrid["candidates"])), set(map(key, full["candidates"]))
                )
                self.assertEqual(full["candidates"][:5], five["candidates"])
                self.assertEqual(full["candidates"][:10], ten["candidates"])
                self.assertEqual(
                    [s for s in ten["candidates"] if s["score"] >= t], filt["candidates"]
                )

    def test_protocol_a(self):
        data = cases("A", [])
        for idx, original in enumerate(read(path_for("hybrid", "test"))):
            gold = set(map(key, original["gold_evidence"]))
            prev = set()
            for example in inject(original):
                n = example["noise"]
                row = data[f"A{n}"][idx]
                items = row["candidates"]
                self.assertEqual(list(map(key, items)), list(map(key, example["candidates"])))
                self.assertEqual(len(items), len(gold) + n)
                ids = set(map(key, items))
                self.assertTrue(gold <= ids and prev <= ids)
                self.assertTrue(all(d != row["cord_id"] for d, _ in ids - gold))
                prev = ids
                filtered = data[f"A{n}_filtered"][idx]
                self.assertEqual(
                    [s for s in items if s["score"] >= filtered["threshold"]],
                    filtered["candidates"],
                )

    def test_thinking_and_cache(self):
        class Recorder(OfflineClient):
            def create(self, **kw):
                self.kw = kw
                return super().create(**kw)

        client = Recorder()
        rows = {"B_rerank": read(path_for("rerank", "test", 10))[:1]}
        with TemporaryDirectory() as tmp:
            args = (rows, Path(tmp), client, "deepseek-flash", "json_object")
            run(*args)
            self.assertEqual(client.kw["extra_body"], {"thinking": {"type": "disabled"}})
            run(*args, "enabled")
            self.assertEqual(client.kw["extra_body"], {"thinking": {"type": "enabled"}})
            self.assertNotIn("temperature", client.kw)
            run(*args, "disabled")
            self.assertEqual(client.calls, 2)
            self.assertEqual(
                [p["thinking"] for p in read(Path(tmp) / "predictions.jsonl")],
                ["disabled", "enabled"],
            )

    def test_dense_pool(self):
        t = json.loads((OUT / "dense_threshold_dev.json").read_text())["recommended"]["threshold"]
        for split in SPLITS:
            for src, dst, kept in zip(
                read(path_for("dense", split)),
                read(path_for("dense_rerank", split)),
                read(path_for("dense_filtered", split, 10)),
                strict=True,
            ):
                self.assertEqual(src["claim_id"], dst["claim_id"])
                for item in dst["candidates"]:
                    original = src["candidates"][item["dense_rank"] - 1]
                    self.assertEqual(key(original), key(item))
                    self.assertEqual(original["score"], item["dense_score"])
                self.assertEqual(
                    [c for c in dst["candidates"][:10] if c["score"] >= t], kept["candidates"]
                )

    def test_schema(self):
        for bad in (
            "null",
            "{}",
            '{"label":"A","rationale":"x"}',
            '{"label":"REFUTE","rationale":"ok","debug":1}',
            '{"label":"REFUTE","label":"SUPPORT","rationale":"ok"}',
        ):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_four_categories(self):
        g = "SUPPORT"
        self.assertEqual(classify(g, "REFUTE", {g, "REFUTE"}, g, False), "benchmark_conflict")
        self.assertEqual(classify(g, "REFUTE", {g}, g, False), "recall_missing")
        self.assertEqual(classify(g, "REFUTE", {g}, "REFUTE", True), "reasoning_error")
        self.assertEqual(classify(g, "REFUTE", {g}, g, True), "retrieval_interference")

    def test_end_to_end_offline_resume_and_report(self):
        data = cases("both", ["hybrid", "rerank", "filtered"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            client = OfflineClient()
            run({"A0": data["A0"][:5]}, out, client, "fixture", "json_object")
            with (out / "predictions.jsonl").open("ab") as f:
                f.write(b'{"incomplete"')
            result = run(data, out, client, "fixture", "json_object")
            distinct = {json.dumps(messages(r)) for rows in data.values() for r in rows}
            self.assertEqual(client.calls, len(distinct))
            self.assertEqual(len(read(out / "predictions.jsonl")), 2061)
            self.assertEqual(result, run(data, out, client, "fixture", "json_object"))
            self.assertEqual(client.calls, len(distinct))
            report(data, result, out)
            summary = json.loads((out / "metrics.json").read_text())
            self.assertEqual(summary["B_rerank"]["all"]["attribution"]["conflicting_groups"], 75)
            self.assertEqual(summary["B_rerank"]["support_refute"]["n"], 153)
            self.assertAlmostEqual(summary["B_rerank"]["all"]["accuracy"], 76 / 229)
            self.assertTrue((out / "noise_accuracy.png").exists())
            self.assertTrue((out / "B_rerank_all_examples.csv").exists())
