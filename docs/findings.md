# Findings and known weaknesses

## Embedding truncation
Descriptions average about 3,600 characters (roughly 800 tokens), but bge-small-en-v1.5 reads at most 512 tokens (max_seq_length 512). The tail of most postings is not embedded. Text embedded: title + ". " + description.

## Scores are bunched
Cosine scores fall in a narrow band (about 0.73-0.88 across five spot-check queries, even for weak matches). Absolute scores are not comparable across queries, so evaluation and fusion use ranks, not score thresholds.

## Lexical confusion
"entry level data analyst" returned two "Data Entry Specialist" postings in the top 5. The model matched surface words ("entry", "data") rather than the role.

## Constraints are ignored
For "remote python developer", dense retrieval returned five Python Developer postings. None of the five mention remote work (checked against the full description). The index contains 183 postings that mention both Python and "remote" (a loose upper bound, since the match also catches phrases like "remote desktop"). The model matches the role and treats "remote" as ordinary text.
Planned fix: extract constraints (remote, location, experience level) in the agent and apply them as SQL filters, then measure the change on the constraint queries.
Data limit: `remote_allowed` is about 85% null and `location` is inconsistent ("United States" is the most common value), so filters will only be partial.

## Repeated titles
The corpus has many postings with identical titles (for example 41 "Staff Accountant"). Correctness in evaluation is defined by a rule, not by specific job_ids.

## HTML entities left in text
The cleaning step strips HTML tags but does not decode entities. 13 postings contain "&amp" and 8 contain numeric entities ("&#"), about 0.15% of 13,965. Embeddings and BM25 see the raw entity text. Impact judged negligible and not fixed. If the index is rebuilt, add html.unescape to clean_text in load.py.

## Experience level column is noisy
formatted_experience_level is null for about 31% of postings and is sometimes wrong: a "Senior Accountant" posting was labeled Entry level. Rules for the entry-level queries (c02, c05) combine the column with title terms and exclude senior titles. Pools are small (c02 has 8 matches), so precision@10 is capped for those queries.



Rules are title-based and undercount. For d01, three Cloud/Data Architect postings, a BI Lead and a Database Engineer were in the top 10 and counted as wrong, although some may do pipeline work. Reported precision is a lower bound on true relevance. In c05, "Entry Level Accounting Graduate" was rejected by the v1 rule (fixed in v2).

Dense retrieval drops half of a compound query. For d06 (React front end and Node backend) the top 8 were React front-end roles without Node. For c08 (contract + Texas) all ten were software engineers with neither constraint applied. For t05 ("data analyst") three of ten were Data Engineers.

add the miss analysis from before (compound queries lose half their constraints in c08 and d06, "data analyst" returned data engineers, rules undercount true relevance) and the c05 rule fix.

## Fusion results (queries v2)
Hybrid (RRF k=60, pool 50) has the best overall MRR (0.860 vs dense 0.720, BM25 0.728). P@10 is 0.593 vs 0.564 (dense) and 0.486 (BM25), a difference within noise on 28 queries. Against dense, 8 queries improved the rank of the first correct result and 3 declined.
Hybrid lowers P@10 on some title queries (t01, t02, t03, t06 each by 0.1-0.2): merging in BM25's weaker results dilutes lists that dense already got right.
Constraint queries are not solved. c08 (contract + Texas) is a miss for dense and hybrid, and in BM25 the first correct job sits at rank 10. c01 (remote python developer) has a correct job at rank 1 under hybrid but only 1 of 10 results is correct.

## Rule limits seen in hybrid results
Title rules undercount. In c07, "Senior Java/Embedded/C++ Software Engineer" were rejected by the exact-phrase rule. In d11, "Software Engineer in Test" and "Testing Engineer" were rejected. In d08, "Tenant Coordinator" and "Lease Administrator" were rejected. Reported precision is a lower bound, and its error may differ between retrievers.

## Latency
Median per query (run_eval, includes query embedding): dense 17.1 ms, BM25 35.6 ms, hybrid 58.8 ms. BM25 (rank_bm25) is the slowest component.

## API latency (hybrid, one machine, 10 requests per query after warm-up)
Median total 29.5-35.6 ms (embedding 14.6-19.2 ms, BM25 11.8-18.5 ms, dense search and fusion about 0 ms). The first request after startup was slower (embed 119 ms vs about 25 ms warm), consistent with model warm-up.
Rare BM25 spikes: 475 ms once, and about 210 ms in 2 of 40 timed requests, on different queries each time, so not query-specific. Cause not investigated.
run_eval's hybrid median (58.8 ms) is higher because the evaluation set has many long descriptive queries. Query length probably drives it, but this wasn't measured.

## Data quality seen through the API
Many postings are recruiter messages with little job content, and some rank first on title match alone (for example "java developer W2"). Some experience_level and work_type labels contradict the text (an "Entry level" posting asking for 2+ years of experience, a FULL_TIME posting describing a contract), so filters on these columns will be unreliable.

## Agent, prompt v1 (openai/gpt-oss-120b on Groq, 30 candidates, 400-character excerpts)
**Remote claims.** Checked against full postings for "remote python developer": of 5 returned jobs, the remote-related claims were supported for 4 and wrong for 1 (job 3694101447: matched "Hybrid (Tuesday-Thursday remote)", but the posting lists Tuesday-Thursday as on-site days and never says remote). Its gaps field contradicted its matched field, and validation did not catch it. Small sample, and only remote claims were checked.

**Absence claims come from the truncated excerpt.** For the pipeline query, three "absence" claims in gaps were checked against full postings. In all three, the information the LLM called missing starts after the 400-character excerpt it was given: SQL at char 588 (job 3691795980, "Strong understanding of SQL") and char 1265 (job 3693051916, "Strong SQL skills"), and pipelines at char 605 (job 3701315556, DATA PIPELINES listed as required). The model's statements about what it did see were accurate (for example "complex SQL queries" at char 286 in job 3701315556). Prompt v1 did not tell the model that the text was truncated, so it wrote "no mention" about the whole posting. Three jobs, so this is a pattern, not a rate.
Dense retrieval reads roughly 2,000 characters per posting (512 tokens, approximate conversion), so the LLM sees much less than the retriever did.

**Constraint query.** For "contract software engineer in Texas", hybrid retrieval alone returned no job satisfying the c08 rule in its top 10. The agent returned two jobs (3693585655, 3693050076), and the posting text of both states Houston and contract. One of them was BM25's top result in the Day 6 check. The model returned 2 jobs, not 5. One query, not a result.

**Other observations.** Gaps sometimes list things the query did not ask for (location, contract type), and matched items sometimes repeat metadata fields (Full-time, Contract). The LLM score is mostly round numbers (for example 100, 90, 85, 70, 65), so it is an ordering label, not a calibrated probability.

Next: prompt v2 (excerpt declared as truncated, gaps worded as "not shown in the excerpt"), then 800-character excerpts, each tested on its own.

## Agent, prompt v2 (same model, 30 candidates, same 400-character excerpts)
Change: told the model that each posting is only the first ~400 characters, and to word gaps as "not shown in the excerpt: ...", never "the posting does not mention".
Pipeline query: the three gaps that were false in v1 (SQL at char 588 and 1265, pipelines at char 605) are now worded as "not shown in the excerpt" and are accurate. Metadata items (Full-time, Contract) no longer appear in matched for the remote query. The job whose matched and gaps contradicted each other in v1 (3694101447) is no longer in the top 5; not shown to be caused by the prompt.
Not fixed: ranking is still driven by the excerpt (job 3693051916 ranks last because its SQL requirement sits at char 1265), some gaps are not things the query asked for, and the Texas query still returns 2 jobs. Three queries, one run each.

## Candidate pool check: "contract software engineer in Texas" (hybrid, top 30)
Of the 30 candidates, 4 are CONTRACT jobs in Texas by metadata: 2 are software roles (3693050076, 3693585655), which are exactly the 2 the agent returned, and 2 are not (Design Engineer, Maritime Diesel Engine Analyst). The model dropped no valid candidates. The c08 rule counts 14 matching jobs in the corpus, but at most 1-2 of them are in the 30 candidates, so retrieval recall is the limit: hybrid ranks by topic and barely reacts to "contract" or "Texas".
Five Texas software roles in the pool are labeled FULL_TIME; work_type has contradicted posting text before, so some may be mislabeled (not checked).
Implication: constraints should filter before retrieval, with a fallback because the labels are unreliable (work_type and experience_level sometimes contradict the text, location is often just "United States", remote_allowed is about 85% null).

## Agent with filters (extract, filter before retrieval, bounded relaxation) - manual runs
Extraction was correct on all four queries (CONTRACT+TX; remote; CONTRACT; none). Matching jobs: 149, 2,293, 1,665 and 13,965 (no constraint).
"contract software engineer in Texas": the unfiltered agent returned 2 jobs and its 30 candidates held 4 Texas contract jobs by label; with the filter, retrieval searched 149 matching jobs and the agent returned 5. [Spot check of 2 returned jobs against the text: ...]
"remote python developer": 4 of 5 results are fully remote or "Remote USA" by their text; the fifth is a hybrid schedule. The remote filter is a loose text match (any mention of "remote" in title or description).
The pipeline query has no constraints; its result is identical to the unfiltered run.
Cost: one extra LLM call per uncached query (1.5-3.5 s observed once each). A 429 on one run was retried by the client and succeeded.

## Saved agent state (Day 11)
The graph is compiled with an in-memory checkpointer, and every search runs on a fresh thread_id. A follow-up request for result n reads the saved ranked list and the posting text and runs nothing else; a test with a counting retriever and a counting LLM checks that the counts do not change.
Design choice: one thread per search. Reusing a thread for a second search would carry over candidates, errors and follow-up fields from the first (a stale-state bug described in the Observable Job Agent Phase 2 notes). Refining a search on the same thread would need explicit resets, and is not built.
Limits: checkpoints are lost on restart and are per process. A persistent checkpointer (SQLite) would fix the first but was not added.
Cost: each uncached POST /agent/search makes up to 2 LLM calls (extraction and ranking); repeated queries are served from the disk cache.
[Manual check: search for "contract software engineer in Texas", follow-up on rank 2 returned the stored explanation and posting with no LLM log line; rank 9 and an unknown thread id both returned 404; after a server restart the old thread id was unknown.]

## Filters and agent evaluation (Day 10)
Constraint extraction was correct on the four queries checked by hand (CONTRACT+TX; remote; CONTRACT; none). Matching jobs: 149, 2,293, 1,665 and 13,965 (no constraint).
Agent vs hybrid at k=5 on the 28 frozen queries: hybrid MRR 0.860 / P@5 0.629; agent without filters 0.899 / 0.707; agent with filters 0.899 / 0.743. Filters changed 3 queries (c01 P@5 0.4 to 0.6, c03 0.8 to 1.0, c08 0.2 to 0.8, with c08 returning 5 jobs instead of 2). The other 25 were identical, which also shows that extraction does not disturb unconstrained queries. c02, c05 and c07 did not move, as expected: nothing extracts experience level.
Candidate-pool check for c08: the unfiltered 30 candidates held 4 jobs labeled CONTRACT in Texas, 2 of them software roles, which are the 2 the agent returned. Retrieval recall, not the LLM, was the limit.
Caveats: rules match titles and the agent sees titles; rules for c01, c03, c04, c06 and c08 use the same columns as the filters; the agent configuration was tuned while looking at three of these queries; hit@5 is saturated. A held-out query set and blind hand labeling are the fair next test.
Operational: Groq returned 403 once (network) and a daily token limit stopped one query mid-evaluation (it fell back to retrieval order, was rerun after the window reset, and the final tables show 0 degraded queries). A real rank call uses about 5.6k tokens.
Relaxation order (work type, then remote, then state) is a design choice and was not tuned.

## Judge calibration (28 hand-labeled pairs, 3 queries)
Pool: the union of hybrid's and the filtered agent's top 5 for c01, c08 and d01 (chosen because their title rules looked weakest), shuffled, labeled by me from the shown columns and 800-character excerpt before running the judge. I labeled 21 of 28 pairs relevant.
LLM judge (openai/gpt-oss-120b, strict rubric) agreed with my labels on 17 of 28 (kappa 0.31); the title rules also agreed on 17 of 28 (kappa 0.27). The judge never called a pair relevant that I rejected, but it missed 11 of my 21 relevant pairs (recall 48%); the rules missed 10 (recall 52%).
5 of the judge's 11 disagreements cite a failed constraint shown in the columns (hybrid rather than remote; full-time or outside Texas for a contract-in-Texas query). 6 are about role fit or content missing from the excerpt (DevOps and frontend for "python developer"; Cloud/Data Architects and a Database Developer for the pipeline query). I did not resolve whether my labels or the judge's strictness are right on the constraint cases.
Conclusion: neither the judge nor the title rules is a reliable replacement for hand labels on this sample, and the judge is not better than the rules. Limits: 28 pairs from queries chosen for weak rules, one labeler, the judge is the same model that ranked the results, and excerpts show only the first 800 characters.