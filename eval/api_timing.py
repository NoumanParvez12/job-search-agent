import statistics as st

import httpx

queries = ["python developer", "java developer", "remote python developer", "staff accountant"]
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=60) as c:
    c.get("/search", params={"q": "warm up", "retriever": "hybrid"})
    for q in queries:
        runs = [c.get("/search", params={"q": q, "retriever": "hybrid"}).json()["timings_ms"]
                for _ in range(10)]
        for stage in ("embed_ms", "bm25_ms", "total_ms"):
            v = [r[stage] for r in runs]
            print(f"{q[:28]:<28} {stage:<9} median {st.median(v):6.1f}  max {max(v):6.1f}")