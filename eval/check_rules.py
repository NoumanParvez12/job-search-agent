import yaml
from rules import load_jobs, matching_ids
df = load_jobs()
queries = yaml.safe_load(open("eval/queries.yaml", encoding="utf-8"))
n = len(df)

for q in queries:
  ids = matching_ids(q["rule"], df)
  pct = 100 * len(ids) / n
  flag = ""
  if len(ids) < 10:
    flag = " <-- TOO FEW: hit is hard to earn fairly"
  elif pct > 5:
    flag = "  <-- TOO BROAD: hit@10 will be trivial"
    
  print(f"{q['id']:<5} {q['group']:<12} {len(ids):>5} matches ({pct:.1f}%){flag}")
  print(f"      query: {q['query']}")
  for t in df[df["job_id"].isin(ids)]["title"].head(3):
    print(f"      e.g. {t}")