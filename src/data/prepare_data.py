"""Materialize validated claims, documents, and sentence-level retrieval units."""
import argparse
import json
from pathlib import Path

if __package__:
    from .check_covid import PROCESSED, RAW, load_dataset, normalize, sentence, stats
else:
    from check_covid import PROCESSED, RAW, load_dataset, normalize, sentence, stats


def write_jsonl(path, rows):
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    print(f"{path.name}: {count} rows")


def prepare(raw, output):
    docs, splits = load_dataset(raw)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "corpus.jsonl", docs.values())
    write_jsonl(output / "sentences.jsonl", (
        sentence(doc, i) for doc in docs.values() for i in range(len(doc["abstract"]))
    ))
    for split, rows in splits.items():
        print(f"{split}: trimming boundary whitespace on {stats(rows)['claims_needing_strip']} claims")
        write_jsonl(output / f"{split}.jsonl", (normalize(r, docs, split) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PROCESSED)
    args = parser.parse_args()
    prepare(args.raw, args.output)
