from src.agent.filters import (
    RELAX_ORDER,
    Constraints,
    active_filters,
    filter_job_ids,
    without,
)

MIN_POOL = 5       # fewer matching jobs than this triggers relaxation
MAX_RELAX = 2


def make_apply_filters_node(db):
    def apply_filters(state):
        c = Constraints(**(state.get("constraints") or {}))
        return {"n_matching": len(filter_job_ids(c, db))}
    return apply_filters


def route_after_filters(state):
    c = Constraints(**(state.get("constraints") or {}))
    n, done = state["n_matching"], state.get("relax_count", 0)
    if n < MIN_POOL and active_filters(c) and (done < MAX_RELAX or n == 0):   # zero matches always relaxes
        return "relax"
    return "retrieve"


def relax(state):
    c = Constraints(**state["constraints"])
    for name in RELAX_ORDER:
        if name in active_filters(c):
            return {"constraints": without(c, name).model_dump(),
                    "relax_count": state.get("relax_count", 0) + 1,
                    "relaxations": [f"dropped {name}={getattr(c, name)} (only {state['n_matching']} matching jobs)"]}
    return {}