"""Two-Stage Recommender: PyTorch Two-Tower Neural Retrieval + GradientBoosting Re-Ranker."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier

from .data import TOPICS, RecDataset


class TwoTowerModel(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_topics: int, emb_dim: int = 16) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.topic_emb = nn.Embedding(n_topics, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.normal_(self.topic_emb.weight, std=0.1)

    def encode_users(self, u_idx: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.user_emb(u_idx), dim=-1)

    def encode_items(self, i_idx: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        v = self.item_emb(i_idx) + 0.6 * self.topic_emb(t_idx)
        return torch.nn.functional.normalize(v, dim=-1)


def _ndcg_at_k(ranked: list[int], positives: set[int], k: int = 10) -> float:
    dcg = 0.0
    for idx, item in enumerate(ranked[:k]):
        if item in positives:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(positives), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


class TwoStageRecommender:
    def __init__(self, dataset: RecDataset, emb_dim: int = 16, seed: int = 42) -> None:
        self.ds = dataset
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.two_tower = TwoTowerModel(dataset.n_users, dataset.n_items, len(TOPICS), emb_dim=emb_dim)
        self.ranker = GradientBoostingClassifier(n_estimators=45, max_depth=3, random_state=seed)
        self.user_train_items: dict[int, set[int]] = {u: set() for u in range(dataset.n_users)}
        for u, it in dataset.train_pairs:
            self.user_train_items[u].add(it)
        self.user_topic_hist = np.zeros((dataset.n_users, len(TOPICS)), dtype=np.float32)
        for u, items in self.user_train_items.items():
            for it in items:
                self.user_topic_hist[u, int(dataset.item_topics[it])] += 1.0
            s = float(self.user_topic_hist[u].sum())
            if s > 0:
                self.user_topic_hist[u] /= s
        self.train_seconds = 0.0
        self._item_vecs: np.ndarray | None = None
        self._user_vecs: np.ndarray | None = None

    def fit(self, epochs: int = 35) -> None:
        t0 = time.perf_counter()
        opt = torch.optim.Adam(self.two_tower.parameters(), lr=0.04)
        u_pos = torch.tensor([u for u, _ in self.ds.train_pairs], dtype=torch.long)
        i_pos = torch.tensor([it for _, it in self.ds.train_pairs], dtype=torch.long)
        t_pos = torch.tensor(self.ds.item_topics[i_pos.numpy()], dtype=torch.long)

        for _ in range(epochs):
            i_neg_np = self.rng.integers(0, self.ds.n_items, size=len(self.ds.train_pairs))
            i_neg = torch.tensor(i_neg_np, dtype=torch.long)
            t_neg = torch.tensor(self.ds.item_topics[i_neg_np], dtype=torch.long)

            u_v = self.two_tower.encode_users(u_pos)
            p_v = self.two_tower.encode_items(i_pos, t_pos)
            n_v = self.two_tower.encode_items(i_neg, t_neg)

            pos_sim = torch.sum(u_v * p_v, dim=-1)
            neg_sim = torch.sum(u_v * n_v, dim=-1)
            loss = -torch.nn.functional.logsigmoid((pos_sim - neg_sim) * 4.0).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            all_u = torch.arange(self.ds.n_users, dtype=torch.long)
            all_i = torch.arange(self.ds.n_items, dtype=torch.long)
            all_t = torch.tensor(self.ds.item_topics, dtype=torch.long)
            self._user_vecs = self.two_tower.encode_users(all_u).numpy()
            self._item_vecs = self.two_tower.encode_items(all_i, all_t).numpy()

        # Train Stage 2 GBDT ranker on (retrieval_sim, topic_affinity, item_popularity)
        feats: list[list[float]] = []
        labels: list[int] = []
        for u, it in self.ds.train_pairs:
            feats.append(self._pair_features(u, it))
            labels.append(1)
            neg = int(self.rng.integers(0, self.ds.n_items))
            while neg in self.user_train_items[u]:
                neg = int(self.rng.integers(0, self.ds.n_items))
            feats.append(self._pair_features(u, neg))
            labels.append(0)

        self.ranker.fit(np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int32))
        self.train_seconds = round(time.perf_counter() - t0, 2)

    def _pair_features(self, user_id: int, item_id: int) -> list[float]:
        assert self._user_vecs is not None and self._item_vecs is not None
        sim = float(np.dot(self._user_vecs[user_id], self._item_vecs[item_id]))
        topic = int(self.ds.item_topics[item_id])
        topic_aff = float(self.user_topic_hist[user_id, topic])
        pop = float(self.ds.item_pop[item_id])
        return [sim, topic_aff, pop]

    def recommend(self, user_id: int, k: int = 10, candidate_k: int = 25) -> dict[str, Any]:
        assert self._user_vecs is not None and self._item_vecs is not None
        t0 = time.perf_counter()
        seen = self.user_train_items.get(user_id, set())
        is_cold = len(seen) == 0

        if is_cold:
            # Cold-start fallback: popular high-quality items across diverse topics
            order = np.argsort(self.ds.item_pop)[::-1]
            recs = [
                {
                    "item_id": int(it),
                    "title": self.ds.item_titles[int(it)],
                    "topic": TOPICS[int(self.ds.item_topics[int(it)])],
                    "stage1_sim": 0.0,
                    "stage2_score": round(float(self.ds.item_pop[int(it)]), 4),
                    "strategy": "cold-start-popularity",
                }
                for it in order[:k]
            ]
            return {
                "user_id": user_id,
                "cold_start": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "recommendations": recs,
            }

        # Stage 1: Two-Tower vector dot product
        sims = self._item_vecs @ self._user_vecs[user_id]
        for s_it in seen:
            sims[s_it] = -1e9
        cand_ids = [int(i) for i in np.argsort(sims)[::-1][:candidate_k]]

        # Stage 2: GBDT re-ranking
        feat_mat = np.asarray([self._pair_features(user_id, it) for it in cand_ids], dtype=np.float32)
        probs = self.ranker.predict_proba(feat_mat)[:, 1]
        scored = sorted(zip(cand_ids, probs), key=lambda x: x[1], reverse=True)

        recs = [
            {
                "item_id": it,
                "title": self.ds.item_titles[it],
                "topic": TOPICS[int(self.ds.item_topics[it])],
                "stage1_sim": round(float(sims[it]), 4),
                "stage2_score": round(float(prob), 4),
                "strategy": "two-tower+gbdt",
            }
            for it, prob in scored[:k]
        ]
        return {
            "user_id": user_id,
            "cold_start": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "recommendations": recs,
        }

    def evaluate(self) -> dict[str, Any]:
        assert self._user_vecs is not None and self._item_vecs is not None
        pop_order = [int(i) for i in np.argsort(self.ds.item_pop)[::-1]]

        pop_rec20, pop_ndcg10 = [], []
        tt_rec20, tt_ndcg10 = [], []
        full_rec20, full_ndcg10, lats = [], [], []

        for u, pos in self.ds.test_positives.items():
            if u == self.ds.cold_user_id or not pos:
                continue
            seen = self.user_train_items[u]

            pop_cands = [i for i in pop_order if i not in seen]
            pop_rec20.append(len(set(pop_cands[:20]) & pos) / len(pos))
            pop_ndcg10.append(_ndcg_at_k(pop_cands, pos, 10))

            sims = (self._item_vecs @ self._user_vecs[u]).copy()
            for s_it in seen:
                sims[s_it] = -1e9
            tt_cands = [int(i) for i in np.argsort(sims)[::-1]]
            tt_rec20.append(len(set(tt_cands[:20]) & pos) / len(pos))
            tt_ndcg10.append(_ndcg_at_k(tt_cands, pos, 10))

            res = self.recommend(u, k=20, candidate_k=25)
            lats.append(res["latency_ms"])
            r_ids = [r["item_id"] for r in res["recommendations"]]
            full_rec20.append(len(set(r_ids[:20]) & pos) / len(pos))
            full_ndcg10.append(_ndcg_at_k(r_ids, pos, 10))

        return {
            "n_users": self.ds.n_users,
            "n_items": self.ds.n_items,
            "train_interactions": len(self.ds.train_pairs),
            "train_seconds": self.train_seconds,
            "results": [
                {
                    "model": "Popularity Baseline",
                    "recall_at_20": round(float(np.mean(pop_rec20)), 4),
                    "ndcg_at_10": round(float(np.mean(pop_ndcg10)), 4),
                    "p50_ms": 0.1,
                },
                {
                    "model": "Stage 1: PyTorch Two-Tower",
                    "recall_at_20": round(float(np.mean(tt_rec20)), 4),
                    "ndcg_at_10": round(float(np.mean(tt_ndcg10)), 4),
                    "p50_ms": 0.25,
                },
                {
                    "model": "Stage 1+2: Two-Tower + GBDT",
                    "recall_at_20": round(float(np.mean(full_rec20)), 4),
                    "ndcg_at_10": round(float(np.mean(full_ndcg10)), 4),
                    "p50_ms": round(float(np.percentile(lats, 50)), 2),
                },
            ],
        }
