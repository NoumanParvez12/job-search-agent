def rrf(rankings, k: int = 60):
    """Reciprocal rank fusion. rankings: list of ranked job_id lists, best first."""
    scores = {}
    for ranked in rankings:
        for rank, job_id in enumerate(ranked, start=1):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, dense, bm25, pool: int = 50, rrf_k: int = 60):
        self.dense, self.bm25, self.pool, self.rrf_k = dense, bm25, pool, rrf_k

    def search(self, query: str, k: int = 10):
        a = [j for j, _ in self.dense.search(query, k=self.pool)]
        b = [j for j, _ in self.bm25.search(query, k=self.pool)]
        return rrf([a, b], k=self.rrf_k)[:k]