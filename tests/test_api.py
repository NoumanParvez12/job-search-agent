from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_search():
    with TestClient(app) as client:                       # runs startup, loads the retrievers
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["jobs"] > 0

        r = client.get("/search", params={"q": "staff accountant", "retriever": "hybrid", "k": 5})
        assert r.status_code == 200
        body = r.json()
        assert len(body["results"]) == 5
        assert "total_ms" in body["timings_ms"]

        job_id = body["results"][0]["job_id"]
        assert client.get(f"/jobs/{job_id}").status_code == 200
        assert client.get("/jobs/1").status_code == 404


def test_validation():
    with TestClient(app) as client:
        assert client.get("/search", params={"q": ""}).status_code == 422
        assert client.get("/search", params={"q": "x", "retriever": "nope"}).status_code == 422
        assert client.get("/search", params={"q": "x", "k": 500}).status_code == 422

def test_agent_validation_and_unknown_thread():
    with TestClient(app) as client:
        assert client.post("/agent/search", json={"query": ""}).status_code == 422
        assert client.get("/agent/does-not-exist/job/1").status_code == 404