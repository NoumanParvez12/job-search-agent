import json
import sqlite3

import numpy as np
import pytest

from src.agent.graph import build_graph
from src.agent.memory import Saver

REPLY = json.dumps({"ranked": [
    {"job_id": 3, "score": 90, "explanation": "fits", "matched": ["a"], "gaps": []},
    {"job_id": 5, "score": 80, "explanation": "ok", "matched": ["b"], "gaps": ["c"]},
]})


class CountingRetriever:
    ids = np.arange(1, 9)

    def __init__(self):
        self.searches = 0

    def search(self, query, k=10, mask=None):
        self.searches += 1
        return [(int(i), 1.0 / i) for i in self.ids][:k]


class CountingLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete_json(self, system, user):
        self.calls += 1
        return self.reply


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "jobs.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE jobs (job_id INTEGER, title TEXT, description TEXT, location TEXT, "
                "work_type TEXT, formatted_experience_level TEXT)")
    for i in range(1, 9):
        con.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?)",
                    (i, f"Job {i}", f"full description of job {i} " * 20, "Austin, TX", "FULL_TIME", None))
    con.commit()
    con.close()
    return str(path)


def cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def search(graph, thread_id):
    return graph.invoke({"query": "q", "errors": [], "relaxations": [], "relax_count": 0,
                         "use_filters": False}, cfg(thread_id))


def test_followup_reads_saved_state_and_reruns_nothing(db):
    retriever, llm = CountingRetriever(), CountingLLM(REPLY)
    graph = build_graph(retriever, llm, db, checkpointer=Saver())
    search(graph, "t1")
    assert (retriever.searches, llm.calls) == (1, 1)
    out = graph.invoke({"followup_rank": 1}, cfg("t1"))
    result = out["followup_result"]
    assert result["job_id"] == 3 and result["title"] == "Job 3" and result["explanation"] == "fits"
    assert "full description of job 3" in result["description"]
    assert (retriever.searches, llm.calls) == (1, 1)        # no new retrieval, no new LLM call


def test_followup_rank_out_of_range_and_empty_thread(db):
    graph = build_graph(CountingRetriever(), CountingLLM(REPLY), db, checkpointer=Saver())
    search(graph, "t1")
    assert "error" in graph.invoke({"followup_rank": 9}, cfg("t1"))["followup_result"]
    assert "error" in graph.invoke({"followup_rank": 1}, cfg("never-searched"))["followup_result"]


def test_threads_are_isolated(db):
    graph = build_graph(CountingRetriever(), CountingLLM(REPLY), db, checkpointer=Saver())
    search(graph, "t1")
    assert graph.get_state(cfg("t1")).values
    assert not graph.get_state(cfg("t2")).values


def test_followup_does_not_retrigger_itself(db):
    graph = build_graph(CountingRetriever(), CountingLLM(REPLY), db, checkpointer=Saver())
    search(graph, "t1")
    graph.invoke({"followup_rank": 1}, cfg("t1"))
    assert graph.get_state(cfg("t1")).values["followup_rank"] == 0