import logging
import time

from langgraph.graph import END, START, StateGraph

from src.agent.nodes.extract import make_extract_node
from src.agent.nodes.filters import make_apply_filters_node, relax, route_after_filters
from src.agent.nodes.followup import make_followup_node
from src.agent.nodes.rank import make_rank_node
from src.agent.nodes.retrieve import make_retrieve_node
from src.agent.state import AgentState

log = logging.getLogger("agent")


def timed(name, fn):
    def wrapper(state):
        t0 = time.perf_counter()
        out = fn(state)
        log.info("node=%s ms=%.1f", name, (time.perf_counter() - t0) * 1000)
        return out
    return wrapper


def route_start(state):
    if state.get("followup_rank", 0) > 0:
        return "followup"
    return "extract" if state.get("use_filters") else "retrieve"


def build_graph(retriever, llm, db="data/jobs.db", checkpointer=None):

    g = StateGraph(AgentState)

    g.add_node("extract", timed("extract", make_extract_node(llm)))
    g.add_node("apply_filters", timed("apply_filters", make_apply_filters_node(db)))
    g.add_node("relax", timed("relax", relax))
    g.add_node("retrieve", timed("retrieve", make_retrieve_node(retriever, db)))
    g.add_node("rank", timed("rank", make_rank_node(llm)))
    g.add_node("followup", timed("followup", make_followup_node(db)))

    g.add_conditional_edges(START, route_start,
                            {"followup": "followup", "extract": "extract", "retrieve": "retrieve"})
    g.add_edge("extract", "apply_filters")
    g.add_conditional_edges("apply_filters", route_after_filters,
                            {"relax": "relax", "retrieve": "retrieve"})
    g.add_edge("relax", "apply_filters")
    g.add_edge("retrieve", "rank")
    g.add_edge("rank", END)
    g.add_edge("followup", END)
    
    return g.compile(checkpointer=checkpointer)