import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
  query: str
  candidates: list[dict]
  ranked: list[dict]
  # reducer: nodes return only the NEW errors and they are appended
  errors: Annotated[list[str], operator.add]
  llm_calls: int
  degraded: bool 
  constraints: dict
  n_matching: int
  relax_count: int
  relaxations: Annotated[list[str], operator.add]
  use_filters: bool
  followup_rank: int
  followup_result: dict