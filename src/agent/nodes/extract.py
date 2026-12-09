from src.agent.filters import Constraints
from src.agent.llm import BudgetExceeded

SYSTEM = """You extract hard constraints from a job-search query.
Return ONLY a JSON object: {"work_type": string or null, "state_code": string or null, "remote": true or null}
- work_type: one of "CONTRACT", "FULL_TIME", "PART_TIME", "TEMPORARY", "INTERNSHIP", or null.
- state_code: the two-letter code of a US state if the query names a state or a city in one, otherwise null.
- remote: true only if the query asks for remote work, otherwise null.
Only fill a field when the query states it explicitly. Do not guess. Job titles, skills and duties are never constraints."""


def make_extract_node(llm):
    def extract(state):
        try:
            raw = llm.complete_json(SYSTEM, f"Query: {state['query']}")
            c = Constraints.model_validate_json(raw)
            return {"constraints": c.model_dump(), "llm_calls": getattr(llm, "calls", 0)}
        except BudgetExceeded as e:
            err = f"extract budget: {e}"
        except Exception as e:      # extraction failure must not stop the search: fall back to no filters
            err = f"extract_error: {type(e).__name__}: {e}"
        return {"constraints": Constraints().model_dump(), "errors": [err],
                "llm_calls": getattr(llm, "calls", 0)}
    return extract