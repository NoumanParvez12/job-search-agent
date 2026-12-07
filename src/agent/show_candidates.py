import sys

from src.agent.nodes.retrieve import make_retrieve_node
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever

node = make_retrieve_node(HybridRetriever(DenseRetriever(), BM25Retriever()))
for c in node({"query": sys.argv[1]})["candidates"]:
    print(c["job_id"], "|", c["title"], "|", c["location"], "|", c["work_type"])