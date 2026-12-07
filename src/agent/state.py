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