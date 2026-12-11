import argparse
import logging

from src.agent.graph import build_graph
from src.agent.llm import LLMClient
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("query")
  ap.add_argument("--filters", action="store_true")
  ap.add_argument("--max-calls", type=int, default=5)      # extract + rank, plus retries
  args = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

  dense, bm25 = DenseRetriever(), BM25Retriever()
  llm = LLMClient(max_calls=args.max_calls)
  graph = build_graph(HybridRetriever(dense, bm25), llm)
  result = graph.invoke({"query": args.query, "errors": [], "relaxations": [],
                       "relax_count": 0, "use_filters": args.filters})
  titles = {c["job_id"]: c["title"] for c in result["candidates"]}
  print(f"\nquery: {args.query} | degraded={result['degraded']} | llm_calls={result['llm_calls']}")
  if args.filters:
      print("constraints:", result.get("constraints"), "| matching jobs:", result.get("n_matching"))
      print("relaxations:", result.get("relaxations"))
  for i, r in enumerate(result["ranked"], 1):
      print(f"\n{i}. [{r['job_id']}] {titles.get(r['job_id'])}  score={r['score']}")
      if r["explanation"]:
          print("   ", r["explanation"])
          print("    matched:", r["matched"])
          print("    gaps:   ", r["gaps"])
  if result["errors"]:
      print("\nerrors:", result["errors"])

if __name__ == "__main__":
    main()
