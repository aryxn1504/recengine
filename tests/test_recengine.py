"""Tests for RecEngine PyTorch Two-Tower retrieval, GBDT re-ranking, cold-start fallback, and API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import _ds, _rec, app


def test_two_stage_recommender_beats_popularity_and_handles_cold_start():
    report = _rec.evaluate()
    by_name = {r["model"]: r for r in report["results"]}
    assert by_name["Stage 1+2: Two-Tower + GBDT"]["ndcg_at_10"] > by_name["Popularity Baseline"]["ndcg_at_10"]
    assert by_name["Stage 1: PyTorch Two-Tower"]["recall_at_20"] >= 0.70

    cold = _rec.recommend(_ds.cold_user_id, k=5)
    assert cold["cold_start"] is True
    assert len(cold["recommendations"]) == 5


def test_fastapi_endpoints():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        r = client.post("/api/recommend", json={"user_id": 0, "k": 8})
        assert r.status_code == 200
        assert len(r.json()["recommendations"]) == 8
