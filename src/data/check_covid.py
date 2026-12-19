"""Read the official newline-delimited Check-COVID files and check references."""
from collections import Counter, defaultdict
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/Check-COVID/Check-COVID"
PROCESSED = ROOT / "data/processed"
SPLITS = ("train", "dev", "test")
LABELS = ("SUPPORT", "REFUTE", "NOTENOUGHINFO")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def records(path):
    with path.open(encoding="utf-8-sig") as file:
        for line_no, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                require(isinstance(row, dict), "expected a JSON object")
            except ValueError as error:
                logging.error("%s:%d: %s", path, line_no, error)
                raise
            yield f"{path}:{line_no}", row


def read_docs(path):
    docs = {}
    for where, doc in records(path):
        try:
            key = doc["cord_id"]
            require(nonempty(key) and key not in docs, f"invalid/duplicate cord_id {key!r}")
            require(nonempty(doc["title"]), "empty/invalid title")
            sentences = doc["abstract"]
            require(isinstance(sentences, list) and sentences, "invalid abstract")
            for i, text in enumerate(sentences):
                require(nonempty(text), f"invalid abstract[{i}]")
            docs[key] = doc
        except (ValueError, TypeError, KeyError) as error:
            logging.error("%s: invalid document: %s", where, error)
            raise
    require(docs, f"{path}: empty corpus")
    return docs


def read_claims(path, docs, expected_auth=None):
    rows = {}
    for where, row in records(path):
        try:
            key = row["id"]
            require(nonempty(key) and key not in rows, f"invalid/duplicate id {key!r}")
            require(nonempty(row["claim"]), "empty/invalid claim")
            require(row["label"] in LABELS, f"unknown label {row['label']!r}")
            require(type(row["is_auth"]) is bool, "invalid is_auth")
            if expected_auth is not None:
                require(row["is_auth"] is expected_auth, "is_auth conflicts with filename")
            sentences = docs[row["cord_id"]]["abstract"]
            evidence = row["evidence_set"]
            require(isinstance(evidence, list) and evidence, "missing or empty evidence_set")
            seen = set()
            for item in evidence:
                i = item["sent_index"]
                require(type(i) is int and 0 <= i < len(sentences), f"bad sent_index {i!r}")
                require(i not in seen, f"duplicate sent_index {i}")
                seen.add(i)
                require(item["type"] in ("PRIMARY", "SUPPLEMENTARY"), f"bad type {item!r}")
            require(any(e["type"] == "PRIMARY" for e in evidence), "no PRIMARY evidence")
            rows[key] = row
        except (KeyError, TypeError, ValueError) as error:
            logging.error("%s: claim id=%r, missing key/reference or invalid data: %s",
                          where, row.get("id"), error)
            raise
    require(rows, f"{path}: empty claim file")
    return rows


def verify_same(actual, reference, path):
    diff = sorted(k for k in actual.keys() | reference.keys()
                  if actual.get(k) != reference.get(k))
    require(not diff, f"{path}: rows disagree with split files: {diff}")


def load_dataset(raw=RAW):
    docs = read_docs(raw / "corpus.json")
    splits, all_rows = {}, {}
    for split in SPLITS:
        prefix = raw / split / f"covidCheck_{split}"
        rows = {}
        for kind in ("composed", "extracted"):
            path = Path(f"{prefix}_{kind}.json")
            part = read_claims(path, docs, kind == "extracted")
            overlap = sorted(part.keys() & all_rows.keys())
            require(not overlap, f"{path}: repeated IDs across files: {overlap}")
            rows.update(part)
            all_rows.update(part)
        if split in ("train", "dev"):
            path = Path(f"{prefix}_composed+extracted.json")
            verify_same(rows, read_claims(path, docs), path)
        splits[split] = list(rows.values())
    path = raw / "Check-COVID_all.json"
    verify_same(all_rows, read_claims(path, docs), path)
    return docs, splits


def stats(rows):
    texts = defaultdict(set)
    for row in rows:
        texts[row["claim"].strip()].add(row["label"])
    return {
        "records": len(rows),
        "labels": dict(Counter(r["label"] for r in rows)),
        "composed": sum(not r["is_auth"] for r in rows),
        "extracted": sum(r["is_auth"] for r in rows),
        "unique_texts": len(texts),
        "texts_with_multiple_labels": sum(len(labels) > 1 for labels in texts.values()),
        "claims_needing_strip": sum(r["claim"] != r["claim"].strip() for r in rows),
        "evidence_types": dict(Counter(e["type"] for r in rows for e in r["evidence_set"])),
        "evidence_count_per_record": dict(sorted(Counter(len(r["evidence_set"]) for r in rows).items())),
    }


def sentence(doc, index):
    return {"cord_id": doc["cord_id"], "sent_index": index, "text": doc["abstract"][index]}


def normalize(row, docs, split):
    doc = docs[row["cord_id"]]
    return {
        "claim_id": row["id"], "claim": row["claim"].strip(), "label": row["label"],
        "split": split, "is_auth": row["is_auth"], "cord_id": row["cord_id"],
        "gold_evidence": [dict(sentence(doc, e["sent_index"]), type=e["type"])
                          for e in row["evidence_set"]],
    }
