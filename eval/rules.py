import re
import sqlite3

import pandas as pd

def load_jobs(db="data/jobs.db"):
  con = sqlite3.connect(db)
  df = pd.read_sql_query(
    "SELECT job_id, title, description, location, work_type, "
        "formatted_experience_level AS exp FROM jobs", con
  )
  df["title_l"] = df["title"].str.lower()
  df["text_l"] = (df["title"] + " " + df["description"]).str.lower()
  df["loc_l"] = df["location"].fillna("").str.lower()
  return df

def _any(series, terms):
    return series.str.contains("|".join(re.escape(t.lower()) for t in terms), regex=True)

def matching_ids(rule: dict, df) -> set:
   m = pd.Series(True, index=df.index)
   if rule.get("title_any"):
      m &= _any(df["title_l"], rule["title_any"])
   if rule.get("title_none"):
      m &= ~_any(df["title_l"], rule["title_none"])
   for term in rule.get("text_all", []):
      m &= df["text_l"].str.contains(re.escape(term.lower()), regex=True)
   if rule.get("text_any"):
      m &= _any(df["text_l"], rule["text_any"])
   if rule.get("exp"):
      m &= df["exp"].fillna("").str.lower() == rule["exp"].lower()
   if rule.get("exp_or_title"):
      e = rule["exp_or_title"]
      m &= (df["exp"].fillna("").str.lower() == e["exp"].lower()) | _any(df["title_l"], e["title_any"])
   if rule.get("work_type"):
      m &= df["work_type"].fillna("").str.upper() == rule["work_type"].upper()
   if rule.get("location_like"):
      m &= df["loc_l"].str.contains(re.escape(rule["location_like"].lower()), regex=True)
   return set(df.loc[m, "job_id"])
    