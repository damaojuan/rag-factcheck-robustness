"""Fetch pinned public model files with curl. Verify Git or LFS hashes."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "models"
PINS = {
    "bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}


def curl(url, dst):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "1024",
            "--speed-time",
            "45",
            "-o",
            str(dst),
            url,
        ],
        check=True,
    )


def verify(path, f):
    if not path.exists() or path.stat().st_size != f["size"]:
        return False
    if "lfs" in f:
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest() == f["lfs"]["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == f["blobId"]


def download(task):
    name, f = task
    path = BASE / name / f["rfilename"]
    if not verify(path, f):
        path.parent.mkdir(parents=True, exist_ok=True)
        curl(f"https://huggingface.co/BAAI/{name}/resolve/{PINS[name]}/{f['rfilename']}", path)
        if not verify(path, f):
            raise ValueError(f"Integrity check failed: {path}")
    print("verified", path, flush=True)


def main():
    BASE.mkdir(exist_ok=True)
    tasks = []
    for name, rev in PINS.items():
        meta = BASE / f"{name}.json"
        if not meta.exists():
            curl(f"https://huggingface.co/api/models/BAAI/{name}/revision/{rev}?blobs=true", meta)
        data = json.loads(meta.read_text(encoding="utf-8"))
        if data["sha"] != rev:
            raise ValueError(name)
        for f in data["siblings"]:
            if f["rfilename"] in {
                "model.safetensors",
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "vocab.txt",
                "special_tokens_map.json",
                "sentencepiece.bpe.model",
            }:
                tasks.append((name, f))
    with ThreadPoolExecutor(6) as executor:
        list(executor.map(download, sorted(tasks, key=lambda x: -x[1]["size"])))


if __name__ == "__main__":
    main()
