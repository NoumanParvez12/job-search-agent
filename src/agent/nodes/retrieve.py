import sqlite3

import numpy as np

from src.agent.filters import Constraints, active_filters, filter_job_ids

RETRIEVE_K = 30
SNIPPET_CHARS = 800


def make_retrieve_node(retriever, db="data/jobs.db", k=RETRIEVE_K):
    def retrieve(state):
        kwargs = {}
        c = Constraints(**(state.get("constraints") or {}))
        if active_filters(c):
            allowed = np.array(filter_job_ids(c, db), dtype=np.int64)
            kwargs["mask"] = np.isin(retriever.ids, allowed)
        results = retriever.search(state["query"], k=k, **kwargs)
        ids = [j for j, _ in results]
        if not ids:
            return {"candidates": [], "errors": ["retrieval returned nothing"]}
        con = sqlite3.connect(db)
        try:
            marks = ",".join("?" * len(ids))
            rows = {r[0]: r for r in con.execute(
                "SELECT job_id, title, location, work_type, formatted_experience_level, description "
                f"FROM jobs WHERE job_id IN ({marks})", ids)}
        finally:
            con.close()
        candidates = [{"job_id": j, "title": rows[j][1], "location": rows[j][2],
                       "work_type": rows[j][3], "experience_level": rows[j][4],
                       "snippet": rows[j][5][:SNIPPET_CHARS]} for j in ids if j in rows]
        return {"candidates": candidates}
    return retrieve