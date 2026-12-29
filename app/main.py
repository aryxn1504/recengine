"""FastAPI server for RecEngine Two-Tower Retrieval & GBDT Re-Ranker."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .config import FRONTEND_PATH
from .data import TOPICS, generate_dataset
from .model import TwoStageRecommender

app = FastAPI(
    title="RecEngine — Two-Tower Retrieval & Ranking Recommender",
    description="PyTorch Two-Tower neural candidate retrieval + GradientBoosting re-ranker with cold-start fallback and Recall@20 / NDCG@10 evaluation.",
    version="1.0.0",
)

_ds = generate_dataset()
_rec = TwoStageRecommender(_ds)
_rec.fit()


class RecommendRequest(BaseModel):
    user_id: int = Field(default=0, ge=0, le=_ds.n_users - 1)
    k: int = Field(default=10, ge=1, le=20)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>RecEngine API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "users": _ds.n_users, "items": _ds.n_items, "cold_user_id": _ds.cold_user_id}


@app.get("/api/users")
def list_users() -> dict[str, Any]:
    sample = []
    for u in [0, 1, 2, 5, 10, _ds.cold_user_id]:
        top_topic = TOPICS[int(_ds.user_prefs[u].argmax())]
        sample.append(
            {
                "user_id": u,
                "label": "Cold-Start User (0 history)" if u == _ds.cold_user_id else f"User #{u} (prefers {top_topic})",
                "history_len": len(_rec.user_train_items[u]),
            }
        )
    return {"users": sample, "cold_user_id": _ds.cold_user_id}


@app.post("/api/recommend")
def recommend(req: RecommendRequest) -> dict[str, Any]:
    return _rec.recommend(user_id=req.user_id, k=req.k)


@app.post("/api/benchmark")
def benchmark() -> dict[str, Any]:
    return _rec.evaluate()
