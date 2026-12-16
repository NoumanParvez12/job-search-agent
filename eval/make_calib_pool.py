import csv
import json
import random
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ["c01", "c08", "d01"]
SNIPPET = 800                                   # the same excerpt length the agent and the judge see
SYSTEMS = {"hybrid": "hybrid_k5", "agent": "agent_filters"}

runs = {}
for name, stem in SYSTEMS.items():
    with open(ROOT / "eval" / "results" / f"{stem}.json", encoding="utf-8") as f:
        runs[name] = json.load(f)

con = sqlite3.connect(ROOT / "data" / "jobs.db")
out_dir = ROOT / "eval" / "calibration"
out_dir.mkdir(exist_ok=True)
rng = random.Random(0)
rows, meta = [], {}

for qid in QUERIES:
    pairs, query = {}, None
    for name, run in runs.items():
        q = next(x for x in run["queries"] if x["id"] == qid)
        query = q["query"]
        for t in q["top"][:5]:
            p = pairs.setdefault(t["job_id"], {"systems": [], "rule": int(t["correct"])})
            p["systems"].append(name)
    ids = list(pairs)
    rng.shuffle(ids)                            # order carries no information about which system returned what
    for j in ids:
        title, loc, wt, exp, desc = con.execute(
            "SELECT title, location, work_type, formatted_experience_level, description "
            "FROM jobs WHERE job_id = ?", (j,)).fetchone()
        pid = f"{qid}-{j}"
        rows.append([pid, qid, query, j, title, loc, wt, exp or "", desc[:SNIPPET], "", ""])
        meta[pid] = {"qid": qid, "job_id": j, "systems": pairs[j]["systems"], "rule": pairs[j]["rule"]}

with open(out_dir / "pool.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["pair_id", "qid", "query", "job_id", "title", "location", "work_type",
                "experience_level", "excerpt", "relevant", "note"])
    w.writerows(rows)
with open(out_dir / "pool_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=1)
print(f"{len(rows)} pairs from {len(QUERIES)} queries")