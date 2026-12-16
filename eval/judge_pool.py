import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.agent.llm import LLMClient  # noqa: E402

SYSTEM = """You judge whether job postings are relevant to a job-search query.
Each posting shows its title, location, work type, experience level and only the FIRST part of its text.
A posting is relevant if a person typing this query would plausibly want to see it.
Constraints stated in the query (work type, location, remote, experience level) must be satisfied by what is shown. If the shown information contradicts a constraint, or a constraint is not shown at all, answer 0.
Return ONLY a JSON object: {"judgments": [{"job_id": int, "relevant": 0 or 1, "reason": "one short sentence"}]}
Give exactly one judgment per posting, using the job_ids provided."""


class Judgment(BaseModel):
    job_id: int
    relevant: Literal[0, 1]
    reason: str = ""


class JudgeOutput(BaseModel):
    judgments: list[Judgment]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=int, default=30, help="seconds after a query that made a real call")
    args = ap.parse_args()

    with open("eval/calibration/pool.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_query = defaultdict(list)
    for r in rows:
        by_query[r["qid"]].append(r)

    results, problems = {}, []
    for n, (qid, items) in enumerate(by_query.items(), 1):
        lines = [f"Query: {items[0]['query']}", "", "Postings:"]
        for r in items:
            job_id = int(r["pair_id"].split("-", 1)[1])
            lines.append(f"[{job_id}] {r['title']} | {r['location']} | {r['work_type']} | "
                         f"{r['experience_level'] or 'not given'}\n{r['excerpt']}")
        llm = LLMClient(max_calls=3)
        try:
            out = JudgeOutput.model_validate_json(llm.complete_json(SYSTEM, "\n".join(lines)))
        except Exception as e:  # noqa: BLE001  deliberate: record the failure and continue with the next query
            problems.append(f"{qid}: {type(e).__name__}: {e}")
            print(f"[{n}/{len(by_query)}] {qid} FAILED")
            continue
        got = {j.job_id: j for j in out.judgments}
        for r in items:
            job_id = int(r["pair_id"].split("-", 1)[1])
            if job_id in got:
                results[r["pair_id"]] = {"relevant": got[job_id].relevant, "reason": got[job_id].reason}
            else:
                problems.append(f"{r['pair_id']}: no verdict returned")
        print(f"[{n}/{len(by_query)}] {qid}: {len(got)} verdicts, llm_calls={llm.calls}")
        if llm.calls > 0 and n < len(by_query):
            time.sleep(args.pause)

    with open("eval/calibration/judge.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"saved {len(results)} of {len(rows)} verdicts")
    for p in problems:
        print("PROBLEM:", p)


if __name__ == "__main__":
    main()