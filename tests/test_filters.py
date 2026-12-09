import json
import sqlite3

import numpy as np
import pytest

from src.agent.filters import Constraints, filter_job_ids
from src.agent.graph import build_graph
from src.retrieval.utils import top_pairs


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "jobs.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE jobs (job_id INTEGER, title TEXT, description TEXT, location TEXT, "
                "work_type TEXT, formatted_experience_level TEXT)")
    rows = [  # id, work_type, location, mentions remote
        (1, "CONTRACT", "Austin, TX", True), (2, "CONTRACT", "Houston, TX", False),
        (3, "CONTRACT", "Newark, NJ", False), (4, "FULL_TIME", "Dallas, TX", False),
        (5, "FULL_TIME", "Plano, TX", False), (6, "FULL_TIME", "Tyler, TX", False),
        (7, "FULL_TIME", "Newark, NJ", False), (8, "PART_TIME", "New Jersey, United States", False),
    ]
    for i, wt, loc, rem in rows:
        con.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?)",
                    (i, f"Job {i}", "fully remote role " * 40 if rem else "on site role " * 40, loc, wt, None))
    con.commit()
    con.close()
    return str(path)


class FakeRetriever:
    ids = np.arange(1, 9)

    def search(self, query, k=10, mask=None):
        return [(int(i), 1.0 / i) for i in self.ids if mask is None or mask[i - 1]][:k]


class RoutedLLM:
    def __init__(self, constraints=None, exc=None):
        self.constraints, self.exc, self.calls = constraints, exc, 0

    def complete_json(self, system, user):
        self.calls += 1
        if "hard constraints" in system:
            if self.exc:
                raise self.exc
            return json.dumps(self.constraints)
        return json.dumps({"ranked": []})


def run(db, llm):
    graph = build_graph(FakeRetriever(), llm, db)
    return graph.invoke({"query": "q", "errors": [], "relaxations": [],
                         "relax_count": 0, "use_filters": True})


def test_filter_job_ids(db):
    assert set(filter_job_ids(Constraints(work_type="CONTRACT"), db)) == {1, 2, 3}
    assert set(filter_job_ids(Constraints(work_type="CONTRACT", state_code="TX"), db)) == {1, 2}
    assert set(filter_job_ids(Constraints(remote=True), db)) == {1}
    assert set(filter_job_ids(Constraints(state_code="NJ"), db)) == {3, 7, 8}   # suffix and name forms


def test_small_pool_relaxes_least_trusted_filter_first(db):
    out = run(db, RoutedLLM({"work_type": "CONTRACT", "state_code": "TX", "remote": None}))
    assert out["relax_count"] == 1 and "work_type" in out["relaxations"][0]
    assert {c["job_id"] for c in out["candidates"]} == {1, 2, 4, 5, 6}      # Texas jobs, any work type


def test_zero_matches_keeps_relaxing(db):
    out = run(db, RoutedLLM({"work_type": "INTERNSHIP", "state_code": None, "remote": None}))
    assert out["relax_count"] == 1
    assert len(out["candidates"]) == 8


def test_extraction_failure_means_no_filters(db):
    out = run(db, RoutedLLM(exc=RuntimeError("boom")))
    assert any(e.startswith("extract_error") for e in out["errors"])
    assert len(out["candidates"]) == 8


def test_bad_values_become_none():
    c = Constraints.model_validate({"work_type": "full time", "state_code": "texas", "remote": None})
    assert c.work_type == "FULL_TIME" and c.state_code is None


def test_top_pairs_mask_and_short_pool():
    scores, ids = np.array([0.1, 0.9, 0.5, 0.7]), np.array([10, 20, 30, 40])
    assert [j for j, _ in top_pairs(scores, ids, 3, np.array([True, False, True, True]))] == [40, 30, 10]
    assert top_pairs(scores, ids, 5, np.array([False, False, False, False])) == []
    assert len(top_pairs(scores, ids, 10, np.array([True, True, False, False]))) == 2