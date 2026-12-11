import json

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer


class ChromaRetriever:
    def __init__(self, data_dir="data", path="data/chroma"):
        emb = np.load(f"{data_dir}/embeddings.npy")
        ids = np.load(f"{data_dir}/embedding_ids.npy")
        with open(f"{data_dir}/embedding_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        self.model = SentenceTransformer(meta["model"])

        client = chromadb.PersistentClient(path=path)
        self.col = client.get_or_create_collection("jobs", metadata={"hnsw:space": "cosine"})
        if self.col.count() != len(ids):
            client.delete_collection("jobs")
            self.col = client.create_collection("jobs", metadata={"hnsw:space": "cosine"})
            for a in range(0, len(ids), 2000):
                b = a + 2000
                self.col.add(ids=[str(i) for i in ids[a:b]], embeddings=emb[a:b].tolist())

    def encode(self, query: str):
        return self.model.encode([query], normalize_embeddings=True)[0]

    def search_vec(self, q, k: int = 10):
        res = self.col.query(query_embeddings=[q.tolist()], n_results=k)
        return [(int(i), 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]  # cosine distance -> similarity

    def search(self, query: str, k: int = 10):
        return self.search_vec(self.encode(query), k)