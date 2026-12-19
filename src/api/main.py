
import logging
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent.graph import build_graph
from src.agent.llm import LLMClient
from src.agent.memory import Saver
from src.api.quota import DailyQuota
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever

DB = "data/jobs.db"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("jobsearch")

state: dict = {}

SAVER = Saver()
QUOTA = DailyQuota()
FALLBACK_DAILY_CAP = 20     # used only when AGENT_DAILY_CAP is set to something that is not a number


def agent_daily_cap() -> int | None:
    """Live agent searches per day for visitors without the owner key, or None for no limit.
    The limit is off unless AGENT_DAILY_CAP is set. Read on every request."""
    raw = os.environ.get("AGENT_DAILY_CAP")
    if raw is None or raw.strip() == "":
        return None
    try:
        return max(int(raw), 0)
    except ValueError:
        return FALLBACK_DAILY_CAP    # a typo should not silently turn the protection off


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    dense = DenseRetriever()
    bm25 = BM25Retriever()
    state["dense"], state["bm25"] = dense, bm25
    state["hybrid"] = HybridRetriever(dense, bm25)
    state["hybrid"].search("warm up", k=1)
    log.info("retrievers loaded in %.1fs", time.perf_counter() - t0)
    cap = agent_daily_cap()
    log.info("live agent daily limit: %s; owner key %s",
             "off" if cap is None else f"{cap} searches per day without the owner key",
             "set" if os.environ.get("AGENT_API_KEY") else "not set")
    yield
    state.clear()


app = FastAPI(title="Job Search API", version="0.1.0", lifespan=lifespan)


def is_owner(x_api_key: str | None = Header(default=None)) -> bool:
    """True when the request carries the owner key (AGENT_API_KEY), which skips the daily cap.
    No header means an ordinary visitor. A header that does not match is rejected with 401.
    If AGENT_API_KEY is not set there is no owner, and a header is ignored."""
    expected = os.environ.get("AGENT_API_KEY")
    if x_api_key is None or not expected:
        return False
    if not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="that key was not accepted")
    return True


class Job(BaseModel):
    job_id: int
    title: str
    location: str | None
    work_type: str | None
    experience_level: str | None
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    retriever: str
    k: int
    results: list[Job]
    timings_ms: dict[str, float]


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def fetch_jobs(ids: list[int]) -> dict:
    # a new connection per call: sqlite connections can't be shared across the threadpool
    con = sqlite3.connect(DB)
    try:
        marks = ",".join("?" * len(ids))
        rows = con.execute(
            "SELECT job_id, title, location, work_type, formatted_experience_level, description "
            f"FROM jobs WHERE job_id IN ({marks})", ids).fetchall()
    finally:
        con.close()
    return {r[0]: r for r in rows}


@app.get("/health")
def health():
    con = sqlite3.connect(DB)
    try:
        n = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    finally:
        con.close()
    return {"status": "ok" if len(state) == 3 else "loading", "jobs": n, "retrievers": sorted(state)}


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, max_length=300),
    retriever: Literal["dense", "bm25", "hybrid"] = "hybrid",
    k: int = Query(10, ge=1, le=50),
):
    t_all = time.perf_counter()
    timings: dict[str, float] = {}

    if retriever == "hybrid":
        results, timings = state["hybrid"].search_with_timings(q, k)
    elif retriever == "dense":
        r = state["dense"]
        t = time.perf_counter()
        qv = r.encode(q)
        timings["embed_ms"] = _ms(t)
        t = time.perf_counter()
        results = r.search_vec(qv, k)
        timings["dense_ms"] = _ms(t)
    else:
        t = time.perf_counter()
        results = state["bm25"].search(q, k)
        timings["bm25_ms"] = _ms(t)

    t = time.perf_counter()
    rows = fetch_jobs([j for j, _ in results])
    timings["db_ms"] = _ms(t)

    jobs = [Job(job_id=j, title=rows[j][1], location=rows[j][2], work_type=rows[j][3],
                experience_level=rows[j][4], snippet=rows[j][5][:300], score=round(s, 4))
            for j, s in results if j in rows]
    timings["total_ms"] = _ms(t_all)
    log.info("search retriever=%s k=%d q=%r timings=%s", retriever, k, q[:60], timings)
    return SearchResponse(query=q, retriever=retriever, k=k, results=jobs, timings_ms=timings)


@app.get("/jobs/{job_id}")
def job_detail(job_id: int):
    con = sqlite3.connect(DB)
    try:
        row = con.execute(
            "SELECT job_id, title, description, location, work_type, formatted_experience_level, listed_date "
            "FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise HTTPException(status_code=404, detail="job not found")
    keys = ["job_id", "title", "description", "location", "work_type", "experience_level", "listed_date"]
    return dict(zip(keys, row))


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    use_filters: bool = True

def agent_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}

@app.get("/agent/quota")
def agent_quota():
    cap = agent_daily_cap()
    if cap is None:
        return {"limit": None, "used": None, "remaining": None, "resets_in_s": None}
    return QUOTA.status(cap)


@app.post("/agent/search")
def agent_search(req: AgentRequest, owner: bool = Depends(is_owner)):
    cap = agent_daily_cap()
    counted = False
    if not owner and cap is not None:
        if not QUOTA.take(cap):
            wait = QUOTA.status(cap)["resets_in_s"]
            raise HTTPException(
                status_code=429,
                detail=f"The live agent has reached today's limit of {cap} searches. "
                       "Search mode still works, and the limit resets at 00:00 UTC.",
                headers={"Retry-After": str(wait)})
        counted = True
    try:
        llm = LLMClient(max_calls=6)     # a fresh call budget for every request
    except RuntimeError as e:
        if counted:
            QUOTA.refund()               # nothing was spent, so the visitor keeps the slot
        raise HTTPException(status_code=503, detail=f"LLM not configured: {e}") from e
    graph = build_graph(state["hybrid"], llm, DB, checkpointer=SAVER)
    thread_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    res = graph.invoke(
        {"query": req.query, "errors": [], "relaxations": [], "relax_counter": 0, "use_filters": req.use_filters},
        agent_config(thread_id),
    )
    cands = {c["job_id"]: c for c in res.get("candidates", [])}
    results = []
    for i, r in enumerate(res.get("ranked", []), 1):
        c = cands.get(r["job_id"], {})
        results.append({"rank": i, "job_id": r["job_id"], "title": c.get("title"),
                        "location": c.get("location"), "score": r["score"],
                        "explanation": r["explanation"], "matched": r["matched"],
                        "gaps": r["gaps"], "source": r.get("source")})
    log.info("agent search q=%r filters=%s llm_calls=%s degraded=%s", req.query[:60],
             req.use_filters, res.get("llm_calls"), res.get("degraded"))
    return {"thread_id": thread_id, "query": req.query, "degraded": res.get("degraded", False),
            "llm_calls": res.get("llm_calls", 0), "constraints": res.get("constraints"),
            "n_matching": res.get("n_matching"), "relaxations": res.get("relaxations", []),
            "errors": res.get("errors", []), "results": results, "total_ms": _ms(t0)}


@app.get("/agent/{thread_id}/job/{rank}")
def agent_followup(thread_id: str, rank: int):
    graph = build_graph(state["hybrid"], None, DB, checkpointer=SAVER)   # this path never calls an LLM
    config = agent_config(thread_id)
    if not graph.get_state(config).values:
        raise HTTPException(status_code=404, detail="unknown thread_id")
    out = graph.invoke({"followup_rank": rank}, config)
    result = out["followup_result"]
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result

@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse("static/index.html")