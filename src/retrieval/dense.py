import json
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

class DenseRetriever:
  def __init__(self, data_dir="data", db="data/jobs.db"):
    self.emb = np.load(f"{data_dir}/embeddings.npy")
    self.ids = np.load(f"{data_dir}/embedding_ids.npy")
    meta = json.load(open(f"{data_dir}/embedding_meta.json"))
    self.model = SentenceTransformer(meta["model"])
    self.con = sqlite3.connect(db)

  def encode(self, query: str):
      return self.model.encode([query], normalize_embeddings=True)[0]

  def search_vec(self, q, k: int = 10):
      scores = self.emb @ q                       # cosine similarity (vectors are unit length)
      top = np.argpartition(-scores, k)[:k]       # k best, unordered
      top = top[np.argsort(-scores[top])]         # sort those k
      return [(int(self.ids[i]), float(scores[i])) for i in top]

  def search(self, query: str, k: int = 10):
      return self.search_vec(self.encode(query), k)

  def title(self, job_id: int) -> str:
    return self.con.execute("SELECT title FROM jobs WHERE job_id = ?", (job_id,)).fetchone()[0]


if __name__ == "__main__":
  r = DenseRetriever()
  for q in ["data engineer with Azure experience",
            "machine learning engineer",
            "staff accountant",
            "entry level data analyst",
            "remote python developer"]:
      print(f"\n> {q}")
      for job_id, score in r.search(q, k=5):
          print(f"  {score:.3f}  {job_id}  {r.title(job_id)}")

  for job_id, _ in r.search("remote python developer", k=5):
    d = r.con.execute("SELECT location, substr(description,1,2000) FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    print(job_id, d[0], "| mentions remote:", "remote" in d[1].lower())

