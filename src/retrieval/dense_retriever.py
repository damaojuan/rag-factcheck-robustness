"""Exact normalized BGE retrieval on a CUDA device, no network access."""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModel, AutoTokenizer
from src.retrieval.common import MODELS, PROCESSED, SPLITS, get_titles, passage, read, save
from src.retrieval.download_models import PINS

NAME = "bge-large-en-v1.5"
INSTRUCTION = "Represent this sentence for searching relevant passages: "


@torch.inference_mode()
def encode(texts, tokenizer, model, batch=64):
    vectors = []
    for start in range(0, len(texts), batch):
        inputs = tokenizer(
            texts[start : start + batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")
        cls = model(**inputs).last_hidden_state[:, 0].float()
        vectors.append(torch.nn.functional.normalize(cls, p=2, dim=1))
    return torch.cat(vectors)


def main():
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), flush=True)
    tok = AutoTokenizer.from_pretrained(MODELS / NAME, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODELS / NAME, local_files_only=True, torch_dtype=torch.float16)
        .to("cuda")
        .eval()
    )
    titles = get_titles()
    sentences = read(PROCESSED / "sentences.jsonl")
    corpus = encode([passage(s, titles) for s in sentences], tok, model)
    for split in SPLITS:
        rows = read(PROCESSED / f"{split}.jsonl")
        claims = list(dict.fromkeys(r["claim"] for r in rows))
        queries = encode([INSTRUCTION + q for q in claims], tok, model)
        scores = queries @ corpus.T
        assert torch.isfinite(scores).all()
        top = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :50]
        rankings = {}
        for text, indices, sims in zip(claims, top.tolist(), scores.gather(1, top).tolist()):
            rankings[text] = [
                dict(sentences[i], rank=j, score=sim)
                for j, (i, sim) in enumerate(zip(indices, sims), 1)
            ]
        save(
            "dense",
            split,
            [dict(r, candidates=rankings[r["claim"]]) for r in rows],
            model=NAME,
            revision=PINS[NAME],
            query_prefix=INSTRUCTION,
            passage="title + space + text",
            pooling="normalized CLS",
            precision="fp16, float32 cosine",
            seed=42,
        )


if __name__ == "__main__":
    main()
