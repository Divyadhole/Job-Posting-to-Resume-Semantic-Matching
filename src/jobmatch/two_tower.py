"""Variant B: two-tower semantic matcher.

Each tower is a pretrained sentence encoder (all-MiniLM-L6-v2, frozen) followed by a
trainable projection head, using the same Tower block as the earlier
two-tower-retrieval-system repo (Linear-ReLU-LayerNorm-Dropout-Linear, L2-normalised)
plus a residual connection so training starts from the pretrained geometry.

The heads are trained with in-batch softmax (InfoNCE) on self-supervised pairs:
query = a resume-shaped view of a posting (see data.pseudo_resume),
item  = that posting's title + description. No eval-corpus posting is used in training.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .text import doc_text

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DOC_CHARS = 1500  # MiniLM truncates at 256 word pieces; this covers that window


class Tower(nn.Module):
    def __init__(self, dim: int = 384, hidden: int = 512, out_dim: int = 384) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(x + self.network(x), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.query_tower = Tower(dim)
        self.item_tower = Tower(dim)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1 / 0.05)))

    def loss(self, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        logits = self.query_tower(q) @ self.item_tower(d).T * self.log_temp.exp().clamp(max=100)
        labels = torch.arange(len(q))
        return (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits.T, labels)) / 2


_encoder = None


def base_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer

        _encoder = SentenceTransformer(BASE_MODEL, device="cpu")
    return _encoder


def encode_base(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    return base_encoder().encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=show_progress,
    ).astype(np.float32)


@dataclass
class TrainReport:
    epochs: int
    train_pairs: int
    val_pairs: int
    val_recall_at_1_base: float
    val_recall_at_1_trained: float
    final_loss: float


def _in_batch_recall(q: np.ndarray, d: np.ndarray, chunk: int = 512) -> float:
    hits = 0
    for s in range(0, len(q), chunk):
        sims = q[s : s + chunk] @ d[s : s + chunk].T
        hits += int((sims.argmax(1) == np.arange(len(sims))).sum())
    return hits / len(q)


def train(q_emb: np.ndarray, d_emb: np.ndarray, epochs: int = 8, batch_size: int = 256,
          lr: float = 1e-3, val_frac: float = 0.05, seed: int = 42) -> tuple[TwoTower, TrainReport]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(q_emb))
    n_val = int(len(idx) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]
    Q, D = torch.from_numpy(q_emb), torch.from_numpy(d_emb)

    model = TwoTower(q_emb.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_val = float("nan")
    for epoch in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(tr))
        total, n = 0.0, 0
        for s in range(0, len(perm) - batch_size + 1, batch_size):
            b = perm[s : s + batch_size]
            loss = model.loss(Q[b], D[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        loss_val = total / max(n, 1)
        print(f"epoch {epoch + 1}/{epochs}  loss {loss_val:.4f}")

    model.eval()
    with torch.no_grad():
        vq = model.query_tower(Q[val]).numpy()
        vd = model.item_tower(D[val]).numpy()
    report = TrainReport(
        epochs=epochs, train_pairs=len(tr), val_pairs=n_val,
        val_recall_at_1_base=_in_batch_recall(q_emb[val], d_emb[val]),
        val_recall_at_1_trained=_in_batch_recall(vq, vd),
        final_loss=loss_val,
    )
    return model, report


class BaseEmbeddingMatcher:
    """Ablation: the frozen sentence encoder alone, no trained towers."""

    name = "minilm_zero_shot"

    def __init__(self, postings: list[dict], item_base: np.ndarray | None = None) -> None:
        self.postings = postings
        self.items = item_base if item_base is not None else encode_base(
            [doc_text(p, DOC_CHARS) for p in postings]
        )

    def scores(self, resume: str) -> np.ndarray:
        return self.items @ encode_base([resume])[0]

    def rank(self, resume: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(resume)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


class TwoTowerMatcher:
    name = "two_tower"

    def __init__(self, postings: list[dict], model: TwoTower, item_base: np.ndarray | None = None) -> None:
        self.postings = postings
        self.model = model.eval()
        base = item_base if item_base is not None else encode_base([doc_text(p, DOC_CHARS) for p in postings])
        with torch.no_grad():
            self.items = self.model.item_tower(torch.from_numpy(base)).numpy()

    def encode_query(self, resume: str) -> np.ndarray:
        with torch.no_grad():
            return self.model.query_tower(torch.from_numpy(encode_base([resume])))[0].numpy()

    def scores(self, resume: str) -> np.ndarray:
        return self.items @ self.encode_query(resume)

    def rank(self, resume: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(resume)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


def load_model(path) -> TwoTower:
    state = torch.load(path, map_location="cpu")
    model = TwoTower(state["query_tower.network.0.weight"].shape[1])
    model.load_state_dict(state)
    return model.eval()
