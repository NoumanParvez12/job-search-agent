from pydantic import BaseModel, Field


class RankedJob(BaseModel):
  job_id: int
  score: int = Field(ge=0, le=100)
  explanation: str
  matched: list[str] = Field(default_factory=list)
  gaps: list[str] = Field(default_factory=list)


class RankOutput(BaseModel):
  ranked: list[RankedJob]