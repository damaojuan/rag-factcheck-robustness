"""Build matched, nested out-of-document hard negatives for Protocol A."""

import hashlib
import random
from src.retrieval.common import OUT, key, path_for, read, require, write_jsonl

SETS = OUT / "protocol_a"
LEVELS = (0, 2, 5)


def clean(s):
    return {k: s[k] for k in ("cord_id", "sent_index", "text")}


def inject(row):
    # Hybrid orders the union of BM25 and dense candidates by RRF.
    used = {" ".join(e["text"].casefold().split()) for e in row["gold_evidence"]}
    pool = []
    for c in row["candidates"]:
        text = " ".join(c["text"].casefold().split())
        if c["cord_id"] == row["cord_id"] or text in used:
            continue
        used.add(text)
        pool.append(c)
        if len(pool) == 5:
            break
    require(len(pool) == 5, f"insufficient distinct negatives for {row['claim_id']}")
    rng = random.Random(int(hashlib.sha256(("42:" + row["claim_id"]).encode()).hexdigest(), 16))
    items = [clean(e) for e in row["gold_evidence"]]
    meta = {k: v for k, v in row.items() if k != "candidates"}
    for n in range(6):
        if n:
            items.insert(rng.randrange(len(items) + 1), clean(pool[n - 1]))
        if n in LEVELS:
            yield dict(meta, noise=n, noise_fraction=n / len(items), candidates=items.copy())


def main():
    from src.rerank.bge_reranker import cutoff, Reranker

    SETS.mkdir(exist_ok=True, parents=True)
    all_rows = [case for r in read(path_for("hybrid", "test")) for case in inject(r)]
    scores = Reranker().scores(all_rows)
    t = cutoff()
    for n in LEVELS:
        raw, filtered = [], []
        for row in all_rows:
            if row["noise"] != n:
                continue
            items = [dict(c, score=scores[row["claim"], key(c)][1]) for c in row["candidates"]]
            raw.append(dict(row, candidates=items))
            # Preserve presentation order and allow even gold to be removed.
            filtered.append(
                dict(row, threshold=t, candidates=[c for c in items if c["score"] >= t])
            )
        write_jsonl(SETS / f"noise{n}.jsonl", raw)
        write_jsonl(SETS / f"noise{n}_filtered.jsonl", filtered)
        print(n, "filtered empty", sum(not r["candidates"] for r in filtered))


if __name__ == "__main__":
    main()
