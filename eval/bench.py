import json
import os
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.retrieval.chroma_store import ChromaRetriever # noqa: E402
from src.retrieval.dense import DenseRetriever # noqa: E402

queries = [q["query"] for q in yaml.safe_load(open("eval/queries.yaml", encoding="utf-8"))]
dense, chroma = DenseRetriever(), ChromaRetriever()

def timed(fn, reps=1):
  out = []
  for _ in range(reps):
    t0 = time.perf_counter()
    fn()
    out.append((time.perf_counter() - t0) * 1000)
  return out

def stats(xs):
  return {"median_ms": round(statistics.median(xs), 3),
          "p95_ms": round(statistics.quantiles(xs, n=20)[18], 3)}

for t in queries[:3]:          # warm-up
    dense.encode(t)


embed_ms = [timed(lambda t=t: dense.encode(t))[0] for t in queries]
vecs = [dense.encode(t) for t in queries]
np_ms = [m for v in vecs for m in timed(lambda v=v: dense.search_vec(v, 10), reps=20)]
ch_ms = [m for v in vecs for m in timed(lambda v=v: chroma.search_vec(v, 10), reps=20)]

overlap, top1 = [], []
for v in vecs:
    a = [i for i, _ in dense.search_vec(v, 10)]
    b = [i for i, _ in chroma.search_vec(v, 10)]
    overlap.append(len(set(a) & set(b)) / 10)
    top1.append(a[0] == b[0])

result = {
    "n_vectors": int(dense.emb.shape[0]),
    "query_embedding": stats(embed_ms),
    "numpy_search": stats(np_ms),
    "chroma_search": stats(ch_ms),
    "top10_overlap_mean": round(statistics.mean(overlap), 3),
    "top1_agreement": round(sum(top1) / len(top1), 3),
}
print(json.dumps(result, indent=2))
json.dump(result, open("eval/results/bench.json", "w"), indent=2)