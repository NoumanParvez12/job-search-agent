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
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from rules import load_jobs, matching_ids  # noqa: E402
from src.agent.graph import build_graph  # noqa: E402
from src.agent.llm import LLMClient  # noqa: E402
from src.agent.nodes.extract import SYSTEM as EXTRACT_SYSTEM  # noqa: E402
from src.agent.nodes.rank import SYSTEM as RANK_SYSTEM  # noqa: E402
from src.agent.nodes.retrieve import RETRIEVE_K, SNIPPET_CHARS  # noqa: E402
from src.retrieval.bm25 import BM25Retriever  # noqa: E402
from src.retrieval.dense import DenseRetriever  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402

DB = "data/jobs.db"
K = 5


def short_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def score(ranked_ids, correct):
    flags = [j in correct for j in ranked_ids[:K]]
    first = next((i + 1 for i, f in enumerate(flags) if f), None)
    return {
        "hit": first is not None,
        "rr": 1 / first if first else 0.0,
        "precision": sum(flags) / K,                          # same denominator as the k=10 runs
        "precision_returned": sum(flags) / len(flags) if flags else 0.0,
        "first_rank": first,
        "flags": flags,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["nofilter", "filters"], required=True)
    ap.add_argument("--pause", type=int, default=60, help="seconds to wait after a query that made real LLM calls")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (for a trial run)")
    args = ap.parse_args()
    use_filters = args.arm == "filters"

    qpath = ROOT / "eval" / "queries.yaml"
    queries = yaml.safe_load(open(qpath, encoding="utf-8"))
    if args.limit:
        queries = queries[:args.limit]
    qhash = hashlib.sha256(qpath.read_bytes()).hexdigest()[:12]

    df = load_jobs()
    titles = dict(zip(df["job_id"], df["title"], strict=True))
    retriever = HybridRetriever(DenseRetriever(), BM25Retriever())

    config = {
        "model": os.environ.get("LLM_MODEL"),
        "rank_prompt_sha": short_hash(RANK_SYSTEM),
        "extract_prompt_sha": short_hash(EXTRACT_SYSTEM) if use_filters else None,
        "snippet_chars": SNIPPET_CHARS, "retrieve_k": RETRIEVE_K, "top_n": K, "filters": use_filters,
    }
    print("config:", config, "\nqueries sha:", qhash)

    rows = []
    for n, q in enumerate(queries, 1):
        correct = matching_ids(q["rule"], df)
        llm = LLMClient(max_calls=6)                      # a fresh cap for every query
        graph = build_graph(retriever, llm, DB)
        t0 = time.perf_counter()
        try:
            res = graph.invoke({"query": q["query"], "errors": [], "relaxations": [],
                                "relax_count": 0, "use_filters": use_filters})
        except Exception as e:  # noqa: BLE001  deliberate: one failed query must not stop the evaluation
            res = {"ranked": [], "degraded": True, "errors": [f"run_error: {type(e).__name__}: {e}"]}
        seconds = time.perf_counter() - t0

        ranked = [r["job_id"] for r in res.get("ranked", [])]
        s = score(ranked, correct)
        rows.append({
            "id": q["id"], "group": q["group"], "query": q["query"],
            "pool": len(correct), "max_precision": min(len(correct), K) / K,
            "hit": s["hit"], "rr": round(s["rr"], 4), "precision": round(s["precision"], 3),
            "precision_returned": round(s["precision_returned"], 3),
            "first_rank": s["first_rank"], "latency_ms": round(seconds * 1000, 1),
            "n_returned": len(ranked), "degraded": bool(res.get("degraded")),
            "errors": res.get("errors", []), "constraints": res.get("constraints"),
            "n_matching": res.get("n_matching"), "relaxations": res.get("relaxations", []),
            "llm_calls": llm.calls,
            "top": [{"job_id": j, "title": titles.get(j, "?"), "correct": f}
                    for j, f in zip(ranked, s["flags"], strict=False)],
        })
        print(f"[{n}/{len(queries)}] {q['id']} hit={int(s['hit'])} rr={s['rr']:.2f} P@5={s['precision']:.1f} "
              f"returned={len(ranked)} degraded={rows[-1]['degraded']} llm_calls={llm.calls} {seconds:.1f}s")
        if llm.calls > 0 and n < len(queries):            # only real API traffic needs a pause
            time.sleep(args.pause)

    def agg(rs):
        m = len(rs)
        return {"n": m, "hit": round(sum(r["hit"] for r in rs) / m, 3),
                "mrr": round(sum(r["rr"] for r in rs) / m, 3),
                "precision": round(sum(r["precision"] for r in rs) / m, 3),
                "mean_returned": round(sum(r["n_returned"] for r in rs) / m, 2),
                "degraded": sum(r["degraded"] for r in rs)}

    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    summary = {g: agg(rs) for g, rs in by_group.items()}
    summary["overall"] = agg(rows)

    print(f"\narm: {args.arm} | k={K} | queries.yaml sha {qhash}")
    print(f"{'group':<12}{'n':>3}{'hit@5':>8}{'MRR':>8}{'P@5':>8}{'returned':>10}{'degraded':>10}")
    for g, a in summary.items():
        print(f"{g:<12}{a['n']:>3}{a['hit']:>8.3f}{a['mrr']:>8.3f}{a['precision']:>8.3f}"
              f"{a['mean_returned']:>10.2f}{a['degraded']:>10}")

    out = ROOT / "eval" / "results" / f"agent_{args.arm}{'_trial' if args.limit else ''}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump({"retriever": f"agent_{args.arm}", "k": K, "date": str(date.today()),
               "queries_sha256_12": qhash, "config": config, "summary": summary, "queries": rows},
              open(out, "w", encoding="utf-8"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()