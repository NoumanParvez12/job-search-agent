import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app

# No "with" block, so the startup that loads the model and data does not run.
# The cap and key checks happen before the handler touches any retriever, and LLMClient is
# replaced by a stub that fails, so none of these requests spends tokens.
client = TestClient(app)
BODY = {"query": "python developer", "use_filters": False}


def _no_llm(*args, **kwargs):
    raise RuntimeError("no LLM in this test")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    main.QUOTA.reset()
    monkeypatch.setattr("src.api.main.LLMClient", _no_llm)
    monkeypatch.delenv("AGENT_DAILY_CAP", raising=False)
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    yield
    main.QUOTA.reset()


def test_visitor_is_stopped_when_the_cap_is_zero(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "0")
    response = client.post("/agent/search", json=BODY)
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


def test_cap_counts_searches_that_get_past_llm_setup(monkeypatch):
    def crash_later(*args, **kwargs):
        raise ValueError("a failure after the slot was taken")   # not a RuntimeError, so no refund

    monkeypatch.setenv("AGENT_DAILY_CAP", "2")
    monkeypatch.setattr("src.api.main.LLMClient", crash_later)
    for _ in range(2):
        with pytest.raises(ValueError):          # TestClient re-raises server errors
            client.post("/agent/search", json=BODY)
    assert client.get("/agent/quota").json()["remaining"] == 0
    assert client.post("/agent/search", json=BODY).status_code == 429


def test_failed_llm_setup_gives_the_slot_back(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "1")
    assert client.post("/agent/search", json=BODY).status_code == 503
    assert client.get("/agent/quota").json()["used"] == 0
    assert client.post("/agent/search", json=BODY).status_code == 503


def test_owner_key_skips_the_cap(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "0")
    monkeypatch.setenv("AGENT_API_KEY", "secret-for-test")
    response = client.post("/agent/search", json=BODY, headers={"X-API-Key": "secret-for-test"})
    assert response.status_code == 503        # got past the cap, then stopped at the missing LLM
    assert client.get("/agent/quota").json()["used"] == 0


def test_wrong_owner_key_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "secret-for-test")
    response = client.post("/agent/search", json=BODY, headers={"X-API-Key": "not-the-key"})
    assert response.status_code == 401


def test_header_is_ignored_when_no_owner_key_is_configured(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "0")
    response = client.post("/agent/search", json=BODY, headers={"X-API-Key": "anything"})
    assert response.status_code == 429


def test_no_limit_when_the_cap_is_not_set():
    # the autouse fixture removed AGENT_DAILY_CAP, so a visitor gets past the cap and stops at the missing LLM
    assert client.post("/agent/search", json=BODY).status_code == 503
    assert client.get("/agent/quota").json()["limit"] is None


def test_a_cap_that_is_not_a_number_falls_back_to_20(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "twelve")
    assert client.get("/agent/quota").json()["limit"] == 20


def test_quota_endpoint_shape(monkeypatch):
    monkeypatch.setenv("AGENT_DAILY_CAP", "5")
    data = client.get("/agent/quota").json()
    assert data["limit"] == 5 and data["used"] == 0 and data["remaining"] == 5
    assert 0 < data["resets_in_s"] <= 86400