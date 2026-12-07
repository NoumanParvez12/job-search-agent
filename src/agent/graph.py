import logging
import time

from langgraph.graph import END, START, StateGraph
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

def build_graph(retriever, llm, db="data/jobs.db"):

  g = StateGraph(AgentState)

  g.add_node("retrieve", timed("retrieve", make_retrieve_node(retriever, db)))
  g.add_node("rank", timed("rank", make_rank_node(llm)))

  g.add_edge(START, "retrieve")
  g.add_edge("retrieve", "rank")
  g.add_edge("rank", END)
  
  return g.compile()