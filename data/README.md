# Data

## Source
LinkedIn Job Postings Dataset (2023), by rajatraj0502 on Kaggle.
Link: https://www.kaggle.com/datasets/rajatraj0502/linkedin-job-2023?resource=download
License: This file is released under the Open Database License (ODbL).
Downloaded: 2026-11-27

The raw files are not committed to this repo. To reproduce, download the dataset
from the link above and unzip it into `data/raw/`.

## What I used
- `job_postings.csv`: 15,886 rows, 27 columns. Used for title, description,
  location, work type, experience level, company id and listing date.
- `job_skills.csv`: despite the name, this holds coarse category codes
  (for example IT, SALE, MGMT, ENG), not individual skills. Loaded as
  `job_categories`. Real skills are not in this dataset (`skills_desc` is about
  99% empty), so the agent extracts matched skills and gaps from the job
  description at explanation time.

## Cleaning rules (src/ingestion/load.py)
| Rule | Reason |
|---|---|
| Drop rows with missing title or description | Nothing to embed or search |
| Strip HTML tags, collapse whitespace | Cleaner text for embedding and BM25 |
| Drop descriptions under 200 characters | Stub postings carry no signal |
| Drop duplicate `job_id` | Primary key must be unique |
| Drop duplicate (title, description) | Reposted jobs would inflate hit rate |
| Convert `listed_time` (ms) to a date | Readable column for SQL |

Result: 15,886 raw rows -> 13,965 jobs (about 12% removed).
[Optional: add a per-rule breakdown, see the snippet below.]

## Final schema (data/jobs.db, SQLite)
- `jobs(job_id PK, title, description, location, work_type,
  formatted_experience_level, company_id, listed_date)`
- `job_categories(job_id FK, category)`: 23,389 rows

## Known limitations
- The corpus is general, not tech-only. Accounting, admin, sales and customer
  service dominate the most common titles. About 148 postings are data/ML roles
  (data scientist, data engineer, data analyst, ML engineer) and about 569 are
  software or developer roles.
- 599 jobs (about 4%) have no category code. They are kept, and category is
  treated as optional metadata.
- `location` is messy: "United States" is the most common value (1,086 jobs),
  so location is not a reliable filter.
- Descriptions average about 3,600 characters, which is longer than most small
  embedding models read. Embeddings may only cover the start of each posting.
- Data is a snapshot from 2023, not live listings.