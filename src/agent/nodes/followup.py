import sqlite3


def make_followup_node(db):
  def followup(state):
    ranked = state.get("ranked") or []
    n = state.get("followup_rank", 0)
    if not ranked:
      return {"followup_result": {"error": "no earlier search results on this thread"}, "followup_rank": 0}
    if not 1 <= n <= len(ranked):
      return {"followup_result": {"error": f"rank must be between 1 and {len(ranked)}"}, "followup_rank": 0}
    item = ranked[n - 1]
    con = sqlite3.connect(db)
    try:
      row = con.execute(
        "SELECT title, location, work_type, formatted_experience_level, description "
        "FROM jobs WHERE job_id = ? ", (item["job_id"],)).fetchone()
    finally:
      con.close()
    if row is None:
        return {"followup_result": {"error": f"job {item['job_id']} not found"}, "followup_rank": 0}
    keys = ["title", "location", "work_type", "experience_level", "description"]
    return {"followup_result": {"rank": n, **item, **dict(zip(keys, row, strict=True))},
            "followup_rank": 0}       # reset, so a later input cannot re-trigger this path by accident
  return followup
