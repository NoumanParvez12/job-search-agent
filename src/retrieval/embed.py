import json
import sqlite3
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB = "data/jobs.db"

limit = int(sys.argv[1]) if len(sys.argv) > 1 else None   # e.g. 50 or 200 for a test run

con = sqlite3.connect(DB)
rows = con.execute("SELECT job_id, title, description FROM jobs ORDER BY job_id").fetchall()
if limit:
    rows = rows[:limit]

ids = np.array([r[0] for r in rows], dtype=np.int64)
texts = [f"{r[1]}. {r[2]}" for r in rows]

model = SentenceTransformer(MODEL_NAME)
print("model:", MODEL_NAME, "| max_seq_length:", model.max_seq_length)

t0 = time.time()
emb = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,     # unit length, so cosine similarity = dot product
    show_progress_bar=True,
    convert_to_numpy=True,
).astype(np.float32)
secs = time.time() - t0
print(f"embedded {len(texts)} jobs in {secs:.1f}s ({secs / len(texts):.3f}s per job)")

suffix = "_test" if limit else ""
np.save(f"data/embeddings{suffix}.npy", emb)
np.save(f"data/embedding_ids{suffix}.npy", ids)
with open(f"data/embedding_meta{suffix}.json", "w") as f:
    json.dump({"model": MODEL_NAME, "max_seq_length": model.max_seq_length,
               "n": int(len(ids)), "dim": int(emb.shape[1]),
               "text": "title + '. ' + description"}, f, indent=2)
print("saved", emb.shape)

if limit:
    print(f"estimated full run: {secs / len(texts) * 13965 / 60:.1f} minutes")