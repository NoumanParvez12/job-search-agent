# Job-Search Agent

A job search system that compares keyword, semantic and hybrid retrieval on a real jobs dataset, with a tool-calling agent on top. Built to explore how retrieval, ranking and LLM agents work together, with every change measured against a saved baseline.

**Status: in progress.** Data ingestion, dense/BM25/hybrid retrieval, the evaluation set, a FastAPI search service and a first LangGraph agent (retrieve, then LLM rank) are done. Filters and a reformulation loop, agent evaluation, a re-ranker and Docker are planned.

## Problem
Keyword search misses relevant jobs when the wording differs. This project searches jobs by meaning and lets a user find roles through conversation.

## Planned architecture
1. **Data:** LinkedIn job postings (Kaggle), cleaned and stored in SQLite. See [data/README.md](data/README.md)
2. **Embeddings:** Sentence Transformers for job descriptions
3. **Retrieval:** three retrievers compared on the same queries: dense (cosine similarity in numpy, checked against Chroma), BM25 keyword search, and hybrid using reciprocal rank fusion
4. **Ranking:** an LLM explains and ranks the top results, and an optional trained re-ranker (PyTorch) is tested against the hybrid baseline
5. **Agent:** LangGraph agent with tools, a capped reformulation loop and saved thread state, structured outputs
6. **API:** FastAPI backend
7. **Deployment:** Docker

## Evaluation
- 28 test queries across job families, each with a written rule for which jobs count as correct. How they were written: [eval/README.md](eval/README.md)
- Hit rate, MRR and precision@10 for dense, BM25 and hybrid, with a saved baseline before any other change
- Hit rate with and without the re-ranker
- Agreement between an LLM judge and my own labels on about 10 cases
- Failure cases and known weaknesses in [docs/findings.md](docs/findings.md)

## Results (queries v2, 28 queries, k=10)
| Retriever | hit@10 | MRR | P@10 |
|---|---|---|---|
| Dense (numpy, bge-small) | 0.964 | 0.720 | 0.564 |
| Dense (Chroma) | 0.964 | 0.720 | 0.564 |
| BM25 (rank_bm25) | 1.000 | 0.728 | 0.486 |
| Hybrid (RRF k=60, pool 50) | 0.964 | 0.860 | 0.593 |

Hybrid improves MRR by 0.14 over dense, but P@10 barely changes and constraint queries (remote, location, work type) are not solved. Precision is a lower bound on true relevance, because rules match on titles.

Per group (dense): title 1.000 / 0.833 / 0.850, descriptive 1.000 / 0.681 / 0.543, constraint 0.875 / 0.705 / 0.388 (hit@10 / MRR / P@10).

Query embedding takes 12.2 ms (median), about 17x the exact numpy search (0.72 ms). Chroma's approximate index took 0.98 ms and agreed on 99.6% of top-10 positions. At 13,965 vectors, brute-force numpy is fast enough. One machine, 28 queries, warm model.

hit@10 is near its ceiling (27 of 28 queries hit), so retrievers are compared on MRR and P@10.

### Agent vs hybrid (k=5, same 28 queries and rules)
| System | hit@5 | MRR | P@5 |
|---|---|---|---|
| Hybrid (RRF) | 0.964 | 0.860 | 0.629 |
| Agent, no filters (Groq openai/gpt-oss-120b, prompt v2, 800-char excerpts, 30 candidates) | 1.000 | 0.899 | 0.707 |
| Agent + constraint filters | 1.000 | 0.899 | 0.743 |

Filters changed 3 of 28 queries (c01, c03, c08); all others were identical. Rules match titles and overlap with the filter columns, so constraint gains partly measure agreement with the labels. The agent configuration was tuned while looking at three of these queries, so this is not a held-out result.

## Agent
`uv run python -m src.agent.run "remote python developer"` retrieves 30 candidates with hybrid search, then an LLM returns the top 5 with a fit score, matched items and gaps, based on the first 800 characters of each posting. Configuration used so far: Groq, openai/gpt-oss-120b, temperature 0, prompt v2, 800-character excerpts, 30 candidates. The fit score is an ordering label, not a calibrated probability.
The agent has not been scored on the 28 test queries yet. Findings so far are from three queries checked by hand: [docs/findings.md](docs/findings.md).

## Run the API
Requires `data/jobs.db` and the embeddings (see [data/README.md](data/README.md) and `src/ingestion/`, `src/retrieval/embed.py`).

```powershell
uv run uvicorn src.api.main:app --port 8000
```

Open http://127.0.0.1:8000/docs for an interactive page, or call it directly:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/search?q=python%20developer&retriever=hybrid&k=5"
```

| Endpoint | Purpose |
|---|---|
| `GET /search?q=...&retriever=dense\|bm25\|hybrid&k=10` | Top-k jobs for a query (default retriever: hybrid, k up to 50) |
| `GET /jobs/{job_id}` | Full posting |
| `GET /health` | Status and job count |

Notes:
- `score` is only comparable within one retriever, for ordering: cosine similarity (dense), raw BM25 score (bm25) or reciprocal rank fusion score (hybrid).
- Every response includes `timings_ms` per stage (query embedding, dense search, BM25, fusion, database lookup).
- Retrievers load once at startup, followed by a warm-up search.
- Warm hybrid latency on my machine: median 30-35 ms per request (embedding 15-19 ms, BM25 about 12 ms), with rare BM25 spikes above 200 ms. One machine, short queries.

Tests: `uv run pytest` (the API tests load the real model and data, so they take about 25 seconds).

## Tech
Python, SQLite, Sentence Transformers, numpy, rank_bm25, LangGraph, FastAPI, Docker. PyTorch for the re-ranker if time allows.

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
- 09/12/2026: Scored the agent on the 28 frozen queries at k=5 (hybrid baseline, agent without and with constraint filters). Filters changed 3 queries; one query had fallen back to retrieval order because of Groq's daily token limit and was rerun. Details in README and docs/findings.md.