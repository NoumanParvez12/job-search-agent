import re
import sqlite3
import sys

LIMIT = 400   # characters of each description the agent saw
terms, ids = sys.argv[1].split(","), sys.argv[2:]
con = sqlite3.connect("data/jobs.db")
for jid in ids:
    title, desc = con.execute("SELECT title, description FROM jobs WHERE job_id=?", (jid,)).fetchone()
    hits = list(re.finditer("|".join(map(re.escape, terms)), desc, re.I))
    first = hits[0].start() if hits else None
    seen = "-" if first is None else ("YES" if first < LIMIT else "NO")
    print(f"\n[{jid}] {title}\n   {len(hits)} matches, first at char {first}, inside the {LIMIT}-char excerpt: {seen}")
    for m in hits[:3]:
        a = max(0, m.start() - 80)
        print("   ...", desc[a:m.end() + 80].replace("\n", " "), "...")