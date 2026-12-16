import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cal = ROOT / "eval" / "calibration"

with open(cal / "pool.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
with open(cal / "pool_meta.json", encoding="utf-8") as f:
    meta = json.load(f)
with open(cal / "judge.json", encoding="utf-8") as f:
    judge = json.load(f)

info = {r["pair_id"]: r for r in rows}
human = {r["pair_id"]: int(r["relevant"].strip()) for r in rows if r["relevant"].strip() in ("0", "1")}
if len(human) < 10:
    raise SystemExit(f"only {len(human)} labeled pairs; label at least 10")
ids = [p for p in human if p in judge]
if len(ids) < len(human):
    raise SystemExit(f"judge has no verdict for {len(human) - len(ids)} labeled pairs; rerun eval/judge_pool.py")
n = len(ids)
print(f"{n} labeled pairs, {sum(human.values())} relevant by my labels\n")


def kappa(a, b):
    po = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


for name, pred in (("judge", {p: judge[p]["relevant"] for p in ids}),
                   ("title rules", {p: meta[p]["rule"] for p in ids})):
    a, b = [human[p] for p in ids], [pred[p] for p in ids]
    tp = sum(x == 1 and y == 1 for x, y in zip(a, b, strict=True))
    fp = sum(x == 0 and y == 1 for x, y in zip(a, b, strict=True))   # it says relevant, I said not
    fn = sum(x == 1 and y == 0 for x, y in zip(a, b, strict=True))   # it says not, I said relevant
    tn = n - tp - fp - fn
    print(f"{name} vs my labels: agreement {(tp + tn) / n:.2f} ({tp + tn} of {n}), kappa {kappa(a, b):.2f}")
    print(f"   it says relevant: {tp} agree, {fp} I said not | it says not: {tn} agree, {fn} I said relevant\n")

print("Where the judge disagrees with me:")
for p in ids:
    if judge[p]["relevant"] != human[p]:
        print(f"- [{info[p]['qid']}] {info[p]['title'][:45]} | me={human[p]} judge={judge[p]['relevant']} "
              f"| note: {info[p]['note'] or '-'} | {judge[p]['reason'][:100]}")