from fastapi.testclient import TestClient

from copilot_rag.main import app, rag_store


client = TestClient(app)


def setup_function() -> None:
    rag_store.clear()


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_ingest_and_query_returns_grounded_citation() -> None:
    ingest_payload = {
        "documents": [
            {
                "doc_id": "account-lockout",
                "title": "Account Lockout Policy",
                "content": (
                    "Users are locked out after 5 failed login attempts. "
                    "The lockout expires after 15 minutes or can be reset by support."
                ),
            }
        ]
    }
    ingest_response = client.post("/v1/ingest", json=ingest_payload)
    assert ingest_response.status_code == 200
    assert ingest_response.json()["documents_indexed"] == 1

    query_response = client.post(
        "/v1/query",
        json={"query": "How many failed logins trigger lockout?", "top_k": 2},
    )
    assert query_response.status_code == 200
    body = query_response.json()
    assert body["citations"]
    assert body["citations"][0]["doc_id"] == "account-lockout"
    assert "5 failed login attempts" in body["answer"]


def test_stats_endpoint() -> None:
    client.post(
        "/v1/ingest",
        json={
            "documents": [
                {
                    "doc_id": "billing",
                    "title": "Billing FAQ",
                    "content": "Invoices are generated monthly on the 1st day.",
                }
            ]
        },
    )
    stats = client.get("/v1/stats")
    assert stats.status_code == 200
    payload = stats.json()
    assert payload["documents_indexed"] == 1
    assert payload["chunks_indexed"] >= 1
