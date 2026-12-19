"""Truncated equal-weight reciprocal rank fusion."""

from src.retrieval.common import SPLITS, key, path_for, read, save, require


def fuse(a, b, constant=60):
    candidates = {}
    for source, items in (("bm25", a), ("dense", b)):
        for item in items:
            entry = candidates.setdefault(
                key(item),
                dict(
                    cord_id=item["cord_id"],
                    sent_index=item["sent_index"],
                    text=item["text"],
                    score=0.0,
                ),
            )
            require(entry["text"] == item["text"], "corpus mismatch")
            entry[source + "_rank"] = item["rank"]
            entry["score"] += 1 / (constant + item["rank"])
    ordered = sorted(candidates.values(), key=lambda x: (-x["score"], key(x)))
    return [dict(x, rank=i) for i, x in enumerate(ordered[:50], 1)]


def main():
    for split in SPLITS:
        rows = []
        for a, b in zip(read(path_for("bm25", split)), read(path_for("dense", split)), strict=True):
            require(a["claim_id"] == b["claim_id"] and a["claim"] == b["claim"], "unaligned pools")
            rows.append(dict(a, candidates=fuse(a["candidates"], b["candidates"])))
        save("hybrid", split, rows, rrf_constant=60, depth_per_method=50)


if __name__ == "__main__":
    main()
