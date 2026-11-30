import json
import sys

r = json.load(open("eval/results/dense.json", encoding="utf-8"))
for q in r["queries"]:
    if q["id"] in sys.argv[1:]:
        print(f"\n{q['id']} | {q['query']} | pool {q['pool']}")
        for i, t in enumerate(q["top"], 1):
            print(f"  {i:>2} {'OK ' if t['correct'] else '-- '} {t['title']}")