import re
import sqlite3

import numpy as np
from rank_bm25 import BM25Okapi

STOP = {"a", "an", "and", "are", "as", "at", "be", "by",  "for", "from", "in", "is",
        "it", "of", "on", "or", "that", "the", "to", "with", "will", "you", "your"}
TOKEN = re.compile(r"[a-z0-9]+(?:[+#]+)?")      # keeps c++ and c#, splits ci/cd, node.js, front-end

def tokenize(text: str):
  return [t for t in TOKEN.findall(text.lower()) if t not in STOP]

class BM25Retriever:
  def __init__(self, db="data/jobs.db"):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT job_id, title, description FROM jobs ORDER BY job_id").fetchall()
    self.ids = np.array([r[0] for r in rows], dtype=np.int64)
    docs = [tokenize(f"{r[1]}. {r[2]}") for r in rows]   # same text as the embeddings, but untruncated
    self.bm25 = BM25Okapi(docs)

  def search(self, query: str, k: int = 10):
    scores = self.bm25.get_scores(tokenize(query))
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(self.ids[i]), float(scores[i])) for i in top]


if __name__ == "__main__":
    r = BM25Retriever()
    for q in ["remote python developer", "contract software engineer in Texas",
              "design and build web applications with a React front end and Node backend services"]:
        print(f"\n> {q}")
        for job_id, s in r.search(q, k=5):
            print(f"  {s:.2f}  {job_id}")