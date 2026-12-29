# RecEngine — Two-Stage Retrieval & Ranking Recommender

A **PyTorch + scikit-learn + FastAPI** two-stage recommendation engine combining **Two-Tower neural candidate retrieval (BPR loss)**, **GradientBoosting re-ranking**, **cold-start popularity fallback**, and **Recall@20 / NDCG@10** offline evaluation.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8009
pytest -v
```
