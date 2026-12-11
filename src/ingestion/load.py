import re
import sqlite3

import pandas as pd

RAW = "data/raw"
DB = "data/jobs.db"

def clean_text(s: str) -> str:
  s = re.sub(r"<[^>]+>", " ", str(s)) # strip any HTML
  return re.sub(r"\s+", " ", s).strip()

df = pd.read_csv(f"{RAW}/job_postings.csv")
raw_rows = len(df)

df = df.dropna(subset=["title", "description"])
df["title"] = df["title"].map(clean_text)
df["description"] = df["description"].map(clean_text)
df = df[df["description"].str.len() >= 200]          # drop stub postings
df = df.drop_duplicates(subset="job_id")
df = df.drop_duplicates(subset=["title", "description"])    # reposted jobs
df["listed_date"] = pd.to_datetime(df["listed_time"], unit="ms").dt.strftime("%Y-%m-%d")

jobs = df[["job_id", "title", "description", "location", "work_type", "formatted_experience_level", "company_id", "listed_date"]]

cats = pd.read_csv(f"{RAW}/job_skills.csv")
cats.columns = ["job_id", "category"]
cats = cats[cats["job_id"].isin(jobs["job_id"])]

con = sqlite3.connect(DB)
con.executescript("""
DROP TABLE IF EXISTS jobs;
DROP TABLE IF EXISTS job_categories;
CREATE TABLE jobs (
    job_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    location TEXT,
    work_type TEXT,
    formatted_experience_level TEXT,
    company_id REAL,
    listed_date TEXT
);
CREATE TABLE job_categories (
    job_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
);
CREATE INDEX idx_cat_job ON job_categories(job_id);

""")


jobs.to_sql("jobs", con, if_exists="append", index=False)
cats.to_sql("job_categories", con, if_exists="append", index=False)
con.commit()

print("raw rows:", raw_rows)
print("final jobs:", con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
print("category rows:", con.execute("SELECT COUNT(*) FROM job_categories").fetchone()[0])