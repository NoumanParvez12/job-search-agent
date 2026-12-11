import json
import sqlite3

import numpy as np
import pytest

from src.agent.graph import build_graph
from src.agent.llm import BudgetExceeded, LLMClient


class FakeRetriever:
  ids = np.arange(1, 9)

  def search(self, query, k=10, mask=None):
      out = [(int(i), 1.0 / i) for i in self.ids if mask is None or mask[i - 1]]
      return out[:k]

class FakeLLM:
  def __init__(self, reply=None, exc=None):
    self.reply, self.exc, self.calls = reply, exc, 0

  def complete_json(self, system, user):
    self.calls += 1
    if self.exc:
      raise self.exc
    return self.reply

@pytest.fixture
def db(tmp_path):
  path = tmp_path / "jobs.db"
  con = sqlite3.connect(path)
  con.execute("CREATE TABLE jobs (job_id INTEGER, title TEXT, description TEXT, location TEXT, "
    "work_type TEXT, formatted_experience_level TEXT)")
  for i in range(1, 9):
        con.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?)",
          (i, f"Job {i}", f"description {i} " * 50, "Austin, TX", "FULL_TIME", None))
  con.commit()
  con.close()
  return str(path)


def run(db, llm):
  return build_graph(FakeRetriever(), llm, db).invoke({"query": "python developer", "errors": []})


def entry(job_id, score):
  return {"job_id": job_id, "score": score, "explanation": "fits", "matched": ["python"], "gaps": ["remote"]}


def test_happy_path_sorts_and_drops_unknown_ids(db):
  reply = json.dumps({"ranked": [entry(3, 70), entry(999, 99), entry(5, 95)]})
  out = run(db, FakeLLM(reply))
  assert [r["job_id"] for r in out["ranked"]] == [5, 3]       # 999 was invented, dropped
  assert out["degraded"] is False
  assert any("999" in e for e in out["errors"])
  assert out["llm_calls"] == 1


def test_invalid_json_falls_back_to_retrieval_order(db):
  out = run(db, FakeLLM("this is not json"))
  assert out["degraded"] is True
  assert [r["job_id"] for r in out["ranked"]] == [1, 2, 3, 4, 5]
  assert out["errors"]


def test_budget_exceeded_is_recorded_not_raised(db):
  out = run(db, FakeLLM(exc=BudgetExceeded("cap")))
  assert out["degraded"] is True
  assert any(e.startswith("budget") for e in out["errors"])


def test_llm_client_cache_and_cap(tmp_path):
  class Stub(LLMClient):
    def _call_api(self, system, user):
        return '{"ranked": []}'

  c = Stub(max_calls=1, cache_dir=str(tmp_path), model="test")
  c.complete_json("s", "u")
  c.complete_json("s", "u")                 # same prompt: served from disk
  assert c.calls == 1 and c.cache_hits == 1
  with pytest.raises(BudgetExceeded):
      c.complete_json("s", "different prompt")