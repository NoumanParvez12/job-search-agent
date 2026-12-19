# Job-Search Agent
 
A job search system that compares keyword, semantic and hybrid retrieval on a real jobs dataset, with an LLM agent on top (constraint extraction, filtered retrieval, ranking with explanations). Built to explore how retrieval, ranking and LLM agents work together, with every change measured against a saved baseline.
 
**Status: in progress.** Data ingestion, dense/BM25/hybrid retrieval, the evaluation set, a FastAPI search service, a LangGraph agent (constraint extraction, filtered retrieval, LLM ranking, per-search saved state), judge calibration, a Docker image and a small web UI are done. Deployment is next. A trained re-ranker was dropped (too little labeled data).
 
**Demo video:** [Watch the walkthrough on YouTube](https://youtu.be/JxGs7Wxj3DI)
 
## Problem
Keyword search misses relevant jobs when the wording differs, and neither keyword nor embedding search reliably honors constraints such as "contract" or "Texas". This project searches jobs by meaning, applies explicit constraints as filters, and returns ranked results with an explanation of what matched and what is missing.
 
## Architecture
[![Architecture diagram of noumanparvez12/job-search-agent](https://gitdiagram.com/noumanparvez12/job-search-agent/diagram.png)](https://gitdiagram.com/noumanparvez12/job-search-agent?utm_source=readme&utm_medium=picture)
 
The diagram above is generated from the repository by a third-party tool, so the list below is the reference.
 
1. **Data (done):** LinkedIn job postings (Kaggle), cleaned and stored in SQLite. See [data/README.md](data/README.md)
2. **Embeddings (done):** Sentence Transformers (bge-small) for job descriptions
3. **Retrieval (done):** three retrievers compared on the same queries: dense (cosine similarity in numpy, checked against Chroma), BM25 keyword search, and hybrid using reciprocal rank fusion
4. **Agent (done):** LangGraph graph: an LLM extracts constraints (work type, state, remote), code filters the index, hybrid search retrieves 30 candidates, and an LLM returns the top 5 with matched items and gaps. Filters are relaxed in a fixed order when too few jobs match. Per-search state is saved with a checkpointer
5. **API (done):** FastAPI backend for search and for the agent
6. **Docker and UI (done):** one image runs the API and serves the web page at `/ui`
7. **Next:** deployment. A trained re-ranker was considered and dropped
 
## Evaluation
- 28 test queries across job families, each with a written rule for which jobs count as correct. How they were written: [eval/README.md](eval/README.md)
- Hit rate, MRR and precision@10 for dense, BM25 and hybrid, with a saved baseline before any other change
- The agent is scored at k=5 with and without constraint filters, against hybrid at k=5
- Judge calibration: I labeled 28 query-job pairs by hand and compared an LLM judge and the title rules with my labels (see the build log and [docs/findings.md](docs/findings.md))
- Failure cases and known weaknesses in [docs/findings.md](docs/findings.md)
 
## Results (queries v2, 28 queries, k=10)
| Retriever | hit@10 | MRR | P@10 |
|---|---|---|---|
| Dense (numpy, bge-small) | 0.964 | 0.720 | 0.564 |
| Dense (Chroma) | 0.964 | 0.720 | 0.564 |
| BM25 (rank_bm25) | 1.000 | 0.728 | 0.486 |
| Hybrid (RRF k=60, pool 50) | 0.964 | 0.860 | 0.593 |
 
Hybrid improves MRR by 0.14 over dense, but P@10 barely changes and constraint queries (remote, location, work type) are not solved by retrieval alone. Precision is a lower bound on true relevance, because rules match on titles.
 
Per group (dense): title 1.000 / 0.833 / 0.850, descriptive 1.000 / 0.681 / 0.543, constraint 0.875 / 0.705 / 0.388 (hit@10 / MRR / P@10).
 
Query embedding takes 12.2 ms (median), about 17x the exact numpy search (0.72 ms). Chroma's approximate index took 0.98 ms and agreed on 99.6% of top-10 positions. At 13,965 vectors, brute-force numpy is fast enough. One machine, 28 queries, warm model.
 
hit@10 is near its ceiling (27 of 28 queries hit), so retrievers are compared on MRR and P@10.
 
### Agent vs hybrid (k=5, same 28 queries and rules)
| System | hit@5 | MRR | P@5 |
|---|---|---|---|
| Hybrid (RRF) | 0.964 | 0.860 | 0.629 |
| Agent, no filters | 1.000 | 0.899 | 0.707 |
| Agent + constraint filters | 1.000 | 0.899 | 0.743 |
 
Agent configuration for all reported results: Groq `openai/gpt-oss-120b`, temperature 0, prompt v2, 800-character excerpts, 30 candidates.
 
Filters changed 3 of 28 queries (c01, c03, c08); the other 25 were identical, as expected when no constraint is extracted. For "contract software engineer in Texas" (c08), the unfiltered agent returned 2 jobs (P@5 0.2) and the filtered agent returned 5 (P@5 0.8).
 
Read these numbers with care:
- Rules match job titles and the agent chooses from a list that shows titles, so some agreement is built in.
- Rules for c01, c03, c04, c06 and c08 use the same columns the filters use, so constraint gains partly measure agreement with the labels.
- The agent was tuned (prompt v2, 800-character excerpts) while looking at three of these queries, so this is not a held-out result.
- hit@5 is saturated, so MRR and P@5 carry the comparison. With 28 queries, small differences are noise.
 
## Agent
`uv run python -m src.agent.run "contract software engineer in Texas" --filters` runs the agent from the command line (omit `--filters` to skip constraint extraction).
 
Pipeline: an LLM extracts constraints from the query (work type, US state, remote), plain code filters the index to matching jobs, hybrid search retrieves 30 candidates from them, and an LLM returns the top 5 with a fit score, matched items and gaps, based on the first 800 characters of each posting. If fewer than 5 jobs match the filters, the least trusted filter is dropped (order: work type, remote, state; at most 2 drops, and zero matches always relaxes), and every relaxation is recorded in the output.
 
The fit score is an ordering label, not a calibrated probability. LLM calls are capped per run and cached on disk (`data/llm_cache/`, not committed). A failed LLM call degrades to retrieval order and is recorded in the output instead of crashing the run. Needs `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in a `.env` file (see `.env.example`).
 
## Run the API
Requires `data/jobs.db` and the embeddings (see [data/README.md](data/README.md) and `src/ingestion/`, `src/retrieval/embed.py`).
 
```powershell
uv run uvicorn src.api.main:app --port 8000
```
 
Open http://127.0.0.1:8000/docs for an interactive page, http://127.0.0.1:8000/ui for the web page, or call the API directly:
 
```powershell
Invoke-RestMethod "http://127.0.0.1:8000/search?q=python%20developer&retriever=hybrid&k=5"
```
 
| Endpoint | Purpose |
|---|---|
| `GET /search?q=...&retriever=dense\|bm25\|hybrid&k=10` | Top-k jobs for a query (default retriever: hybrid, k up to 50) |
| `GET /jobs/{job_id}` | Full posting |
| `GET /health` | Status and job count |
| `GET /ui` | Web page for search and the agent |
 
Notes:
- `score` is only comparable within one retriever, for ordering: cosine similarity (dense), raw BM25 score (bm25) or reciprocal rank fusion score (hybrid).
- Every response includes `timings_ms` per stage (query embedding, dense search, BM25, fusion, database lookup).
- Retrievers load once at startup, followed by a warm-up search.
- Warm hybrid latency on my machine: median 30-35 ms per request (embedding 15-19 ms, BM25 about 12 ms), with rare BM25 spikes above 200 ms. One machine, short queries.
 
Tests: `uv run pytest` (the API tests load the real model and data, so they take about 25 seconds; if the network is slow, set `HF_HUB_OFFLINE=1` once the model is cached).
 
## Agent API
Needs the LLM variables in `.env`. With the server running, use `/docs` or the web page:
 
| Endpoint | Purpose |
|---|---|
| `POST /agent/search` with `{"query": "...", "use_filters": true}` | Runs the agent and returns the top 5 with explanations, the extracted constraints, any relaxations, and a `thread_id` |
| `GET /agent/{thread_id}/job/{rank}` | Returns result number `rank` from that earlier search (stored explanation, matched items, gaps and the full posting) |
| `GET /agent/quota` | Live agent searches used and left today, and seconds until the limit resets |
 
How the saved state works: the graph is compiled with an in-memory checkpointer, and every search gets a new `thread_id`. The follow-up endpoint reads the saved state and does not run retrieval or the LLM again (a test with a counting retriever and a counting LLM checks this). One thread per search is deliberate: reusing a thread for a new search would carry over old candidates and follow-up fields.
 
Daily limit (off by default): if `AGENT_DAILY_CAP` is set, `POST /agent/search` is limited to that many live searches per day for the whole site, reset at 00:00 UTC. After that it returns 429 with a `Retry-After` header, before any LLM call, and search mode keeps working. If it is not set there is no limit, which suits running the project on your own machine with your own LLM key. A value that is not a number falls back to 20, so a typo does not switch the protection off. If `AGENT_API_KEY` is set, a request with a matching `X-API-Key` header skips the limit (a header that does not match gets 401); if it is not set, no one skips the limit. A request that fails before reaching the LLM (for example, the LLM variables are missing) gives its slot back. The counter lives in memory, so it resets when the server restarts and is not shared between workers, and it counts repeated queries too, even ones the disk cache could answer. The follow-up endpoint never calls the LLM, so it has no limit. This protects a token budget but is not authentication: search, `/jobs/{id}` and the follow-up need no key.
 
Limits: state is lost when the server restarts and is not shared between workers. Each uncached search spends LLM tokens (the agent allows up to 6 LLM calls per search as a safety cap; the response reports the actual `llm_calls`), so keep the daily limit low enough for your provider's token quota.
 
## Web UI
`static/index.html` is a single page with no framework, served by the API at `/ui`. It has a Search mode (retriever choice, result cards, a "Details" button that loads the full posting from `/jobs/{job_id}`) and an Agent mode (a line showing how many live searches are left today, use-filters checkbox, extracted constraints, relaxations, matched items and gaps, and a "Full posting" button that also uses `/jobs/{job_id}`). Job text is inserted with `textContent`, never as HTML.
 
## Run with Docker
```powershell
docker build -t job-search-agent .
docker run --rm -p 8000:8000 --env-file .env job-search-agent
```
 
Then open http://127.0.0.1:8000/ui or http://127.0.0.1:8000/docs. The image holds the code, the web page, `data/jobs.db`, the embedding files and the downloaded embedding model, so the container does not need the network for retrieval. The agent still needs the LLM variables from `.env`. To limit live agent searches per day (useful only for a public deployment), set `AGENT_DAILY_CAP` in `.env` to match your LLM quota. To skip that limit yourself, add `AGENT_API_KEY=<a long random string>` to `.env` and open `/ui?owner`, which shows a key box.
 
Measured on my machine (Windows, Docker Desktop):
- The first image was 12.8 GB because `uv sync` installed the CUDA build of PyTorch (43 NVIDIA packages in the lockfile). Pointing `torch` at PyTorch's CPU index on Linux (`[tool.uv.sources]` in `pyproject.toml`) gave a 3.44 GB image. The dependency layer went from 710 s to 59 s, and the full build from 1162 s to 134 s.
- `/health` from the container returned 13,965 jobs with all three retrievers.
- `docker stats` showed 1022 MiB of memory after a few requests (not a measured peak), so hosts with 512 MB will not fit it.
 
Don't push the image to a public registry until the dataset license is confirmed: it bundles `jobs.db`.
 
## Known limitations
- Correctness rules match job titles, so precision is a lower bound on true relevance, and constraint rules overlap with the filter columns.
- 28 queries is a small sample, and the agent configuration was tuned while looking at three of them. There is no held-out set yet.
- Labels in the dataset are unreliable: work type and experience level sometimes contradict the posting text, location is often just "United States", and `remote_allowed` is mostly empty. Experience level is not used as a filter.
- The LLM sees the first 800 characters of each posting, so requirements further down are invisible to it.
- Free-tier LLM limits (per-minute and per-day tokens) shape how evaluation runs are done; results are cached on disk.
- The dataset license is not yet confirmed, so there is no public deployment yet. The optional agent limit is global, not per visitor, so one visitor can use the whole day's allowance.
 
More detail in [docs/findings.md](docs/findings.md).
 
## Tech
Python, SQLite, Sentence Transformers (PyTorch), numpy, rank_bm25, LangGraph, FastAPI, Groq (OpenAI-compatible API), Docker, pytest and ruff.
 
## Inspiration
Agent structure and baseline habits follow [Observable Job Agent](https://github.com/jamwithai/observable-job-agent) (MIT). Hybrid retrieval with reciprocal rank fusion follows the idea in the JobMatchAI paper (arXiv 2603.14558). Code is written from scratch.
 
## Build log
- 18/11/2026: Repo created, architecture planned.
- 27/11/2026: Chose the LinkedIn Job Postings 2023 dataset. Cleaned 15,886 raw rows to 13,965 (missing or short descriptions and duplicates removed) and loaded them into SQLite (`jobs`, `job_categories`). Found that the skills file holds category codes, not real skills, so skills will come from descriptions instead.
- 28/11/2026: Embedded 13,965 jobs with bge-small-en-v1.5 (max_seq_length 512, about 30 min on CPU). Wrote numpy cosine top-k retriever. Spot-check: strong on title-style queries; ignored the "remote" constraint and confused "entry level data analyst" with "Data Entry Specialist".
- 29/11/2026: Wrote 28 test queries (6 title, 14 descriptive, 8 constraint) with correctness rules checked against the database before any retriever was scored.
- 30/11/2026: Queries v2: c05 now accepts "accounting" as well as "accountant" (it was inconsistent with d04). Only c05 changed. v1 and v2 dense results kept.
- 01/12/2026: Recorded the dense baseline on queries v1 (sha 2e293514a6a0), then on v2 (sha 3f343fb32943): hit@10 0.964, MRR 0.720, P@10 0.564. numpy and Chroma give identical metrics. Search 0.72 vs 0.98 ms, query embedding 12.2 ms. Kept numpy as the core retriever. Results table above.
- 02/12/2026: Added BM25 and hybrid (RRF k=60, pool 50), settings fixed before scoring. Hybrid MRR 0.860 vs dense 0.720; P@10 0.593 vs 0.564. Constraint queries c01 and c08 not solved by fusion. Median latency: dense 17.1 ms, BM25 35.6 ms, hybrid 58.8 ms.
- 04/12/2026: Added a FastAPI service (`/search` with dense, BM25 and hybrid, `/jobs/{id}`, `/health`) with per-stage timing in the logs; retrievers load once at startup. Warm hybrid latency median 30-35 ms, rare BM25 spikes above 200 ms. 4 tests passing.
- 07/12/2026: Added a LangGraph agent: hybrid retrieval of 30 candidates, then an LLM (Groq, openai/gpt-oss-120b, temperature 0) explains and ranks the top 5 with matched items and gaps. LLM calls are capped and cached on disk, and failures fall back to retrieval order and are recorded in state. Tests run with a fake LLM (8 tests passing in total).
- 07/12/2026: Checked the agent's claims against full postings (tag `agent-prompt-v1`, 400-character excerpts). One remote claim was wrong (an on-site schedule read as remote), and all three false "not mentioned" claims in the pipeline query pointed at text after the excerpt. Details in docs/findings.md.
- 07/12/2026: Prompt v2 (tag `agent-prompt-v2`): told the model each posting is truncated and to word gaps as "not shown in the excerpt". The three false claims became accurate statements on the same jobs. Three queries, one run each, not scored.
- 07/12/2026: Excerpts raised from 400 to 800 characters (tag `agent-excerpt-800`). Spot check: 4 of 4 quoted passages from deeper in postings were present in the text. Candidate-pool check for "contract software engineer in Texas": retrieval is the limit (the model dropped no valid candidates), which motivates filters before retrieval.
- 09/12/2026: Added constraint extraction (work type, state, remote), filtering before retrieval through a mask over the index, and bounded relaxation. Scored the agent on the 28 frozen queries at k=5 (hybrid baseline, agent without and with filters). Filters changed 3 queries; one query had fallen back to retrieval order because of Groq's daily token limit and was rerun. Tag `agent-eval-v1`.
- 10/12/2026: Compiled the agent graph with an in-memory checkpointer. Added `POST /agent/search` (one new thread per search) and `GET /agent/{thread_id}/job/{rank}`, which returns a stored result without re-running retrieval or the LLM. 18 tests passing. Tag `agent-memory-v1`.
- 14/12/2026: Judge calibration: labeled 28 query-job pairs by hand from 3 queries, then compared an LLM judge and the title rules with my labels. Both agreed on 17 of 28 (kappa 0.31 and 0.27); the judge never called a rejected pair relevant but missed 11 of my 21 relevant pairs. Details and caveats in docs/findings.md. Tag `judge-calibration-v1`.
- 16/12/2026: Added a Dockerfile and `.dockerignore` (tag `docker-v1`). The first image was 12.8 GB because `uv sync` pulled the CUDA build of PyTorch. Pinned `torch` to the CPU index on Linux: 3.44 GB, and the build went from 1162 s to 134 s. The container answered `/health` with 13,965 jobs and used 1022 MiB of memory after a few requests. 19 tests pass on Windows (tag `docker-v2`).
- 17/12/2026: Added a single-page web UI served at `/ui` (Search and Agent modes) and copied it into the image (tag `ui-v1`).
 