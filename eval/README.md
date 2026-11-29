# Evaluation

## Test set
`queries.yaml` holds 28 test queries: 6 title lookups, 14 descriptive queries and 8 constraint queries. Each query has a rule (applied by `rules.py`) that decides which jobs count as correct. Correctness is defined by rule, not by job_id, because the corpus has many postings with identical titles. `check_rules.py` prints how many jobs each rule matches, and a rule is only kept if it matches at least 10 jobs and under about 5% of the corpus.

## How the queries were written
- Descriptive queries are written in my own words, with no job title in the query text, so semantic search and keyword search are tested fairly.
- All rules were written from what each role means and were checked against the database, not against any retriever's output. The test set was frozen (commit "Freeze test queries v1") before any retriever was scored.
- Exception: constraint queries c01 (remote python developer) and c02 (entry level data analyst) were chosen because of failures seen in manual spot checks of dense retrieval on Day 3. The rest were written before any retriever was scored.
- After the freeze, a rule changes only if its example titles show it is wrong, and every change is recorded in the build log with the reason. Rules are never changed because a retriever scores badly.

## Metrics
A query is a hit if at least one of the top 10 results satisfies its rule.
- **hit@10:** share of queries with a hit
- **MRR:** mean of 1 / rank of the first correct result
- **precision@10:** share of the top 10 results that are correct

Hit@10 is easy on broad rules (for example d04, about 400 matches), so precision@10 carries those queries. Some queries have small pools (c02 has 8 matches, t03 has 13), which caps precision@10 for them.

## Known limits of this test set
- Rules are loose substring matches on titles, so they can mark borderline roles as correct or miss valid ones.
- The experience level column is about 31% null and sometimes wrong, so entry-level queries (c02, c05) may undercount.
- 28 queries is a small sample, so differences of a few points between retrievers are noise.