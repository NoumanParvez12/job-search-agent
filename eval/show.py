import json
import sys

r = json.load(open(sys.argv[1], encoding="utf-8"))
print("retriever:", r["retriever"])
for q in r["queries"]:
    if q["id"] in sys.argv[2:]:
        print(f"\n{q['id']} | {q['query']} | pool {q['pool']}")
        for i, t in enumerate(q["top"], 1):
            print(f"  {i:>2} {'OK ' if t['correct'] else '-- '} {t['title']}")