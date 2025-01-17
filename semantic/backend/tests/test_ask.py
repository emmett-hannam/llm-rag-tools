from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_api_ask_returns_stable_shape() -> None:
    r = client.post("/api/ask", json={"query": "hello world"})
    assert r.status_code == 200

    data = r.json()
    assert isinstance(data["answer"], str)
    assert isinstance(data["sources"], list)

    meta = data["meta"]
    assert "request_id" in meta
    assert "timestamp" in meta

    # basic sanity: placeholder includes the query
    assert "hello world" in data["answer"]


def test_api_ask_rejects_empty_query() -> None:
    r = client.post("/api/ask", json={"query": ""})
    assert r.status_code == 422
