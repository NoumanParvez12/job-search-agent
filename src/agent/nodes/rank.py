from pydantic import ValidationError
import logging

log = logging.getLogger("agent")

from src.agent.llm import BudgetExceeded
from src.agent.schemas import RankOutput

TOP_N = 5

SYSTEM = f"""You rank job postings for a job-search query.
Return ONLY a JSON object: {{"ranked": [{{"job_id": int, "score": int 0-100, "explanation": str, "matched": [str], "gaps": [str]}}]}}
Rules:
- Return at most {TOP_N} jobs, best first, using only job_ids from the candidate list.
- Base every statement on the posting text shown. Do not invent details.
- "matched": things in the posting that satisfy the query.
- "gaps": things the query asks for that the posting does not show (for example remote work, a location, contract or experience level that is not mentioned).
- "explanation": one or two sentences."""

def build_prompt(query, candidates):
  lines = [f"Query: {query}", "", "Candidates:"]
  for c in candidates:
    lines.append(f"[{c['job_id']}] {c['title']} | {c['location']} | {c['work_type']} | "  f"{c['experience_level']}\n{c['snippet']}")

  return "\n".join(lines)


def fallback(candidates):
  return [{"job_id": c["job_id"], "score": None, "explanation": "", "matched": [], "gaps": [],
      "source": "retrieval_order"} for c in candidates[:TOP_N]]

def make_rank_node(llm):
  def rank(state):
    cands = state.get("candidates", [])
    calls = lambda: getattr(llm, "calls", 0)
    if not cands:
      return {"ranked": [], "degraded": True, "errors": ["no candidates to rank"], "llm_calls": calls()}
    errors, out = [], None
    try:
      raw = llm.complete_json(SYSTEM, build_prompt(state["query"], cands))
      out = RankOutput.model_validate_json(raw)
    except BudgetExceeded as e:
      errors.append(f"budget: {e}")
    except ValidationError as e:
      errors.append(f"bad_output: {e.error_count()} validation errors")
    except Exception as e:      # deliberate: one failed LLM call must not crash the run
      log.exception("rank: LLM call failed")
      errors.append(f"llm_error: {type(e).__name__}: {e}")

    ranked = []
    if out:
      valid, seen = {c["job_id"] for c in cands}, set()
      for r in sorted(out.ranked, key=lambda r: r.score, reverse=True):
        if r.job_id not in valid:
            errors.append(f"dropped unknown job_id {r.job_id}")
        elif r.job_id not in seen:
            seen.add(r.job_id)
            ranked.append({**r.model_dump(), "source": "llm"})
      ranked = ranked[:TOP_N]
    degraded = not ranked
    if degraded:
        ranked = fallback(cands)
    return {"ranked": ranked, "degraded": degraded, "errors": errors, "llm_calls": calls()}
  return rank
