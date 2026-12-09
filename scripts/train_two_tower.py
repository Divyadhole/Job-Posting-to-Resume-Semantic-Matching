"""Train the two-tower projection heads on self-supervised posting pairs."""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jobmatch import paths  # noqa: E402
from jobmatch.data import pseudo_resume, read_jsonl  # noqa: E402
from jobmatch.text import doc_text  # noqa: E402
from jobmatch.two_tower import DOC_CHARS, encode_base, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pool = read_jsonl(paths.TRAIN_PAIRS)
    rng = random.Random(args.seed)
    queries = [pseudo_resume(p, rng) for p in pool]
    docs = [doc_text(p, DOC_CHARS) for p in pool]

    cache = paths.MODELS / "train_base_embeddings.npz"
    if cache.exists():
        z = np.load(cache)
        q_emb, d_emb = z["q"], z["d"]
    else:
        print(f"encoding {len(pool)} training pairs with the base encoder")
        q_emb = encode_base(queries, show_progress=True)
        d_emb = encode_base(docs, show_progress=True)
        paths.MODELS.mkdir(exist_ok=True)
        np.savez(cache, q=q_emb, d=d_emb)

    model, report = train(q_emb, d_emb, epochs=args.epochs, seed=args.seed)
    torch.save(model.state_dict(), paths.TOWER_WEIGHTS)
    paths.REPORTS.mkdir(exist_ok=True)
    (paths.REPORTS / "training.json").write_text(json.dumps(asdict(report), indent=2))
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
