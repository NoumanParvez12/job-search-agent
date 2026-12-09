import sqlite3
from typing import Literal, Optional

from pydantic import BaseModel, field_validator

STATES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
          "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
          "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
          "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
          "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
          "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
          "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
          "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
          "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
          "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
          "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
          "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
WORK_TYPES = ("CONTRACT", "FULL_TIME", "PART_TIME", "TEMPORARY", "INTERNSHIP")
RELAX_ORDER = ("work_type", "remote", "state_code")   # least trusted first; a design choice, not tuned


class Constraints(BaseModel):
    work_type: Optional[Literal["CONTRACT", "FULL_TIME", "PART_TIME", "TEMPORARY", "INTERNSHIP"]] = None
    state_code: Optional[str] = None
    remote: Optional[bool] = None

    @field_validator("work_type", mode="before")
    @classmethod
    def _work_type(cls, v):
        if v is None:
            return None
        v = str(v).strip().upper().replace("-", "_").replace(" ", "_")
        return v if v in WORK_TYPES else None

    @field_validator("state_code", mode="before")
    @classmethod
    def _state(cls, v):
        if v is None:
            return None
        v = str(v).strip().upper()
        return v if v in STATES else None


def active_filters(c: Constraints) -> list[str]:
    out = []
    if c.work_type:
        out.append("work_type")
    if c.remote:                       # only "wants remote" filters; False/None never excludes anything
        out.append("remote")
    if c.state_code:
        out.append("state_code")
    return out


def without(c: Constraints, name: str) -> Constraints:
    return c.model_copy(update={name: None})


def filter_job_ids(c: Constraints, db: str) -> list[int]:
    where, params = [], []
    if c.work_type:
        where.append("work_type = ?")
        params.append(c.work_type)
    if c.state_code:
        where.append("(location LIKE ? OR location LIKE ?)")
        params += [f"%, {c.state_code}", f"{STATES[c.state_code]},%"]
    if c.remote:                       # loose text match: also hits phrases like "remote desktop"
        where.append("(LOWER(title) LIKE '%remote%' OR LOWER(description) LIKE '%remote%')")
    sql = "SELECT job_id FROM jobs" + (" WHERE " + " AND ".join(where) if where else "")
    con = sqlite3.connect(db)
    try:
        return [r[0] for r in con.execute(sql, params)]
    finally:
        con.close()