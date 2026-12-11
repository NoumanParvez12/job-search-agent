import time

import numpy as np


def rrf(rankings, k: int = 60):
    """Reciprocal rank fusion. rankings: list of ranked job_id lists, best first."""
    scores = {}
    for ranked in rankings:
        for rank, job_id in enumerate(ranked, start=1):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, dense, bm25, pool: int = 50, rrf_k: int = 60):
        assert np.array_equal(dense.ids, bm25.ids), "dense and BM25 must index the same jobs in the same order"
        self.ids = dense.ids
        self.dense, self.bm25, self.pool, self.rrf_k = dense, bm25, pool, rrf_k

    def search_with_timings(self, query: str, k: int = 10, mask=None):
        t0 = time.perf_counter()
        qv = self.dense.encode(query)
        t1 = time.perf_counter()
        a = [j for j, _ in self.dense.search_vec(qv, k=self.pool, mask=mask)]
        t2 = time.perf_counter()
        b = [j for j, _ in self.bm25.search(query, k=self.pool, mask=mask)]
        t3 = time.perf_counter()
        fused = rrf([a, b], k=self.rrf_k)[:k]
        t4 = time.perf_counter()
        return fused, {
            "embed_ms": round((t1 - t0) * 1000, 1),
            "dense_ms": round((t2 - t1) * 1000, 1),
            "bm25_ms": round((t3 - t2) * 1000, 1),
            "fusion_ms": round((t4 - t3) * 1000, 1),
        }

    def search(self, query: str, k: int = 10, mask=None):
        return self.search_with_timings(query, k, mask)[0]