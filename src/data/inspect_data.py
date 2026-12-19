"""Inspect file layout, schema and label counts without modifying the dataset."""
import argparse
import json
import os
from pathlib import Path

if __package__:
    from .check_covid import RAW, load_dataset, normalize, stats
else:
    from check_covid import RAW, load_dataset, normalize, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    try:
        display_path = os.path.relpath(args.raw)
    except ValueError:  # A different drive on Windows.
        display_path = args.raw.name
    print("Dataset files under", Path(display_path).as_posix())
    for path in sorted(args.raw.rglob("*")):
        if path.is_file():
            print(path.relative_to(args.raw).as_posix(), path.stat().st_size, "bytes")
    docs, splits = load_dataset(args.raw)
    print("Verified train/dev combined files and Check-COVID_all.json by ID and content.")
    rows = [r for part in splits.values() for r in part]
    for name, part in [*splits.items(), ("all", rows)]:
        print(name, json.dumps(stats(part)))
    print("Documents:", len(docs), "sentences:", sum(len(d["abstract"]) for d in docs.values()))
    example = splits["train"][0]
    print("Raw document:", json.dumps(docs[example["cord_id"]]))
    for label in sorted({r["label"] for r in rows}):
        row = next(r for r in splits["train"] if r["label"] == label)
        print("Raw claim:", json.dumps(row))
        print("Resolved claim:", json.dumps(normalize(row, docs, "train")))


if __name__ == "__main__":
    main()
