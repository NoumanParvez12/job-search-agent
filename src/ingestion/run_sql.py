import sqlite3
import sys

import pandas as pd

db_path = "data/jobs.db"
sql_path = sys.argv[1] if len(sys.argv) > 1 else "docs/sql_checks.sql"

con = sqlite3.connect(db_path)
with open(sql_path, encoding="utf-8") as f:
    statements = [s.strip() for s in f.read().split(";") if s.strip()]

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)

for i, stmt in enumerate(statements, 1):
    print(f"\n--- Query {i} ---")
    print(stmt)
    print(pd.read_sql_query(stmt, con).to_string(index=False))

