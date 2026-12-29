"""Synthetic multi-topic user-item interaction dataset with cold-start split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOPICS = ["AI/ML", "Systems", "Cloud", "Frontend", "Security", "Data"]


@dataclass
class RecDataset:
    n_users: int
    n_items: int
    item_topics: np.ndarray        # (n_items,)
    item_titles: list[str]
    user_prefs: np.ndarray         # (n_users, n_topics)
    train_pairs: list[tuple[int, int]]
    test_positives: dict[int, set[int]]
    item_pop: np.ndarray           # (n_items,)
    cold_user_id: int


def generate_dataset(n_users: int = 120, n_items: int = 80, seed: int = 42) -> RecDataset:
    rng = np.random.default_rng(seed)
    n_topics = len(TOPICS)

    item_topics = rng.integers(0, n_topics, size=n_items)
    item_titles = [f"{TOPICS[int(item_topics[i])]} Item #{i:02d}" for i in range(n_items)]
    item_quality = rng.uniform(0.3, 1.0, size=n_items)

    # User affinity vectors (skewed toward 1-2 favorite topics)
    user_prefs = rng.dirichlet(np.full(n_topics, 0.35), size=n_users).astype(np.float32)

    train_pairs: list[tuple[int, int]] = []
    test_positives: dict[int, set[int]] = {}
    pop_counts = np.zeros(n_items, dtype=np.float32)

    cold_user_id = n_users - 1  # Last user intentionally has 0 train history (cold-start)

    for u in range(n_users - 1):
        scores = user_prefs[u, item_topics] * 0.75 + item_quality * 0.25 + rng.normal(0, 0.05, size=n_items)
        ranked = np.argsort(scores)[::-1]
        n_pos = int(rng.integers(10, 16))
        chosen = ranked[:n_pos]
        split = max(7, int(n_pos * 0.75))
        for it in chosen[:split]:
            train_pairs.append((u, int(it)))
            pop_counts[int(it)] += 1.0
        test_positives[u] = {int(it) for it in chosen[split:]}

    # Give cold user ground-truth hidden preferences for evaluation
    test_positives[cold_user_id] = {int(i) for i in np.argsort(item_quality)[::-1][:5]}

    item_pop = pop_counts / max(1.0, float(pop_counts.max()))
    return RecDataset(
        n_users=n_users,
        n_items=n_items,
        item_topics=item_topics,
        item_titles=item_titles,
        user_prefs=user_prefs,
        train_pairs=train_pairs,
        test_positives=test_positives,
        item_pop=item_pop,
        cold_user_id=cold_user_id,
    )
