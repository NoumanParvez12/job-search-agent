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