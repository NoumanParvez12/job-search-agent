import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)     # retrievers use paths relative to the project root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from rules import load_jobs , matching_ids 

def get_retriever(name):
  if name == "dense":
      from src.retrieval.dense import DenseRetriever
      return DenseRetriever()
  if name == "chroma":
      from src.retrieval.chroma_store import ChromaRetriever
      return ChromaRetriever()
  if name == "bm25":
      from src.retrieval.bm25 import BM25Retriever
      return BM25Retriever()
  if name == "hybrid":
      from src.retrieval.bm25 import BM25Retriever
      from src.retrieval.dense import DenseRetriever
      from src.retrieval.hybrid import HybridRetriever
      return HybridRetriever(DenseRetriever(), BM25Retriever())
  raise SystemExit(f"unknown retriever: {name}")

def score(ranked_ids, correct, k):
  flags = [j in correct for j in ranked_ids[:k]]
  first = next((i + 1 for i, f in enumerate(flags) if f), None)
  return {
    "hit": first is not None,
    "rr": 1 / first if first else 0.0,
    "precision": sum(flags)/k,
    "first_rank": first,
    "flags": flags,
        }

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--retriever", default="dense")
  ap.add_argument("--k", type=int, default=10)
  ap.add_argument("--out", default=None)
  args = ap.parse_args()

  qpath = ROOT / "eval" / "queries.yaml"
  queries = yaml.safe_load(open(qpath, encoding="utf-8"))
  qhash = hashlib.sha256(qpath.read_bytes()).hexdigest()[:12]

  df = load_jobs()
  titles = dict(zip(df["job_id"], df["title"]))
  retriever = get_retriever(args.retriever)

  rows = []
  for q in queries:
    correct = matching_ids(q["rule"], df)
    t0 = time.perf_counter()
    results = retriever.search(q["query"], k=args.k)
    ms = (time.perf_counter() - t0) * 1000
    ranked = [j for j, _ in results]
    s = score(ranked, correct, args.k)
    rows.append({
            "id": q["id"], "group": q["group"], "query": q["query"],
            "pool": len(correct), "max_precision": min(len(correct), args.k) / args.k,
            "hit": s["hit"], "rr": round(s["rr"], 4), "precision": round(s["precision"], 3),
            "first_rank": s["first_rank"], "latency_ms": round(ms, 1),
            "top": [{"job_id": j, "title": titles.get(j, "?"), "correct": f}
                    for j, f in zip(ranked, s["flags"])],
        })

  def agg(rs):
    n = len(rs)
    return {"n":n,
            "hit": round(sum(r["hit"] for r in rs) / n, 3),
            "mrr": round(sum(r["rr"] for r in rs) / n, 3),
            "precision": round(sum(r["precision"] for r in rs) / n, 3)}

  by_group = defaultdict(list)
  for r in rows:
    by_group[r["group"]].append(r)
  summary = {g: agg(rs) for g, rs in by_group.items()}
  summary["overall"] = agg(rows)

  print(f"\nretriever: {args.retriever} | k={args.k} | queries.yaml sha {qhash}")
  print(f"{'group':<12}{'n':>3}{'hit@k':>8}{'MRR':>8}{'P@k':>8}")
  for g, a in summary.items():
      print(f"{g:<12}{a['n']:>3}{a['hit']:>8.3f}{a['mrr']:>8.3f}{a['precision']:>8.3f}")

  print("\nper query (misses first):")
  for r in sorted(rows, key=lambda r: (r["hit"], r["precision"])):
      print(f"  {r['id']:<4} {r['group']:<12} hit={int(r['hit'])} rr={r['rr']:.2f} "
            f"P={r['precision']:.1f} (max {r['max_precision']:.1f})  {r['query'][:60]}")

  meta = json.load(open("data/embedding_meta.json"))
  out = Path(args.out or f"eval/results/{args.retriever}.json")
  out.parent.mkdir(exist_ok=True)
  json.dump({"retriever": args.retriever, "k": args.k, "date": str(date.today()),
              "queries_sha256_12": qhash, "n_jobs": len(df), "embedding": meta,
              "summary": summary, "queries": rows},
            open(out, "w", encoding="utf-8"), indent=2)
  print("\nsaved", out)


if __name__ == "__main__":
  main()
