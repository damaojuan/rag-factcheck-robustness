"""Check the published tables offline, without packages, weights or API access."""

import csv
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "benchmarks"
LABELS = ("SUPPORT", "REFUTE", "NOTENOUGHINFO")


def rows(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PublicResultsTests(unittest.TestCase):
    def test_verification_from_confusion(self):
        matrix = {(r["condition"], r["gold"]): r for r in rows("confusion.csv")}
        summary = rows("verification.csv")
        self.assertEqual(len(summary), 13)
        for result in summary:
            with self.subTest(condition=result["condition"], scope=result["scope"]):
                labels = LABELS if result["scope"] == "all" else LABELS[:2]
                group = {y: matrix[result["condition"], y] for y in labels}
                n = sum(int(r["n"]) for r in group.values())
                self.assertEqual(n, int(result["n"]))
                correct = 0
                scores = []
                for label, row in group.items():
                    actual = int(row["n"])
                    # NEI predictions count as misses even in the S/R subset.
                    self.assertEqual(actual, sum(int(row[y]) for y in LABELS))
                    tp = int(row[label])
                    predicted = sum(int(r[label]) for r in group.values())
                    scores.append(2 * tp / (actual + predicted))
                    self.assertAlmostEqual(scores[-1], float(result["f1_" + label]))
                    correct += tp
                self.assertEqual(correct, int(result["correct"]))
                self.assertAlmostEqual(correct / n, float(result["accuracy"]))
                self.assertAlmostEqual(sum(scores) / len(scores), float(result["macro_f1"]))

    def test_error_totals_and_pairs(self):
        verified = {(r["condition"], r["scope"]): int(r["correct"])
                    for r in rows("verification.csv")}
        counts = rows("attribution.csv")
        for (condition, scope), correct in verified.items():
            if not condition.startswith("B_"):
                continue
            group = [r for r in counts if (r["condition"], r["scope"]) == (condition, scope)]
            errors = (229 if scope == "all" else 153) - correct
            self.assertEqual(len({r["category"] for r in group}), 4)
            self.assertEqual(sum(int(r["count"]) for r in group), errors)
            for r in group:
                self.assertEqual(int(r["errors"]), errors)
                self.assertAlmostEqual(float(r["share"]), int(r["count"]) / errors)
        for r in rows("paired_changes.csv"):
            diff = verified[r["end"], r["scope"]] - verified[r["start"], r["scope"]]
            self.assertEqual(diff, int(r["corrected"]) - int(r["regressed"]))
            self.assertEqual(diff, int(r["net_correct"]))

    def test_retrieval_pools(self):
        table = {(r["split"], r["group"], r["method"]): r for r in rows("retrieval.csv")}
        self.assertEqual(len(table), 40)
        for (split, group, method), row in table.items():
            for metric in ("recall", "hit_rate"):
                scores = [float(row[f"{metric}@{k}"]) for k in (1, 3, 5, 10, 50)]
                self.assertEqual(scores, sorted(scores))
                self.assertTrue(0 <= scores[0] <= scores[-1] <= 1)
                base = {"rerank": "hybrid", "dense_rerank": "dense"}.get(method)
                if base:
                    self.assertEqual(row[metric + "@50"], table[split, group, base][metric + "@50"])

    def test_dev_threshold(self):
        config = json.loads((TABLES / "threshold_dev.json").read_text(encoding="utf-8"))
        self.assertEqual(config["split"], "dev")
        scan = [{k: float(v) for k, v in r.items()} for r in rows("threshold_scan_dev.csv")]
        minimum = config["minimum_relative_recall"] * scan[0]["matched"]
        viable = [r for r in scan if r["matched"] >= minimum]

        def objective(row):
            return row["f1"], row["recall"], -row["threshold"]

        self.assertEqual(max(scan, key=objective), config["best"])
        self.assertEqual(max(viable, key=objective), config["recommended"])

    def test_document_links(self):
        for doc in (ROOT / "README.md", TABLES / "README.md", ROOT / "docs/reproduction.md"):
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
                if link.startswith("https://"):
                    continue
                path, _, anchor = link.partition("#")
                target = (doc.parent / path).resolve() if path else doc
                self.assertTrue(target.is_relative_to(ROOT) and target.is_file(), link)
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                    self.assertIn(anchor, headings)


if __name__ == "__main__":
    unittest.main()
