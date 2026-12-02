import json
import sys

a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
print(f"{a['retriever']} vs {b['retriever']}   (rr = 1/rank of first correct, P = precision@10)")
print(f"{'id':<5}{'group':<13}{'rr A':>6}{'rr B':>6}{'P A':>6}{'P B':>6}  query")
for qa, qb in zip(a["queries"], b["queries"]):
    mark = "  <-- B better" if qb["precision"] > qa["precision"] else (
           "  <-- A better" if qa["precision"] > qb["precision"] else "")
    print(f"{qa['id']:<5}{qa['group']:<13}{qa['rr']:>6.2f}{qb['rr']:>6.2f}"
          f"{qa['precision']:>6.1f}{qb['precision']:>6.1f}  {qa['query'][:45]}{mark}")