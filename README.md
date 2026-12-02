# Job-Search Agent

A job search system that compares keyword, semantic and hybrid retrieval on a real jobs dataset, with a tool-calling agent on top. Built to explore how retrieval, ranking and LLM agents work together, with every change measured against a saved baseline.

**Status: in progress.** Data ingestion, the dense retriever and the evaluation set are done. BM25, hybrid retrieval, the API and the agent are planned.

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

Per group (dense): title 1.000 / 0.833 / 0.850, descriptive 1.000 / 0.681 / 0.543, constraint 0.875 / 0.705 / 0.388 (hit@10 / MRR / P@10).

Query embedding takes 12.2 ms (median), about 17x the exact numpy search (0.72 ms). Chroma's approximate index took 0.98 ms and agreed on 99.6% of top-10 positions. At 13,965 vectors, brute-force numpy is fast enough. One machine, 28 queries, warm model.

hit@10 is near its ceiling (27 of 28 queries hit), so retrievers are compared on MRR and P@10. Precision is a lower bound on true relevance, because rules match on titles.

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