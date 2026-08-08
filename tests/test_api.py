"""API integration tests (no live LLM / DataForSEO calls)."""

from __future__ import annotations


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_create_and_get_profile(client):
    payload = {
        "name": "Surfer SEO",
        "domain": "https://www.surferseo.com",
        "industry": "SEO Software",
        "description": "AI-powered SEO content optimization tool",
        "competitors": ["clearscope.io", "marketmuse.com", "frase.io"],
    }
    create = client.post("/api/v1/profiles", json=payload)
    assert create.status_code == 201
    body = create.get_json()
    assert body["status"] == "created"
    assert body["domain"] == "surferseo.com"
    assert "profile_uuid" in body

    get = client.get(f"/api/v1/profiles/{body['profile_uuid']}")
    assert get.status_code == 200
    stats = get.get_json()["stats"]
    assert stats["total_queries_discovered"] == 0


def test_create_profile_validation_error(client):
    res = client.post("/api/v1/profiles", json={"name": "Only Name"})
    assert res.status_code == 422
    err = res.get_json()["error"]
    assert err["code"] == "validation_error"


def test_profile_not_found(client):
    res = client.get("/api/v1/profiles/does-not-exist")
    assert res.status_code == 404
    assert res.get_json()["error"]["code"] == "not_found"


def test_list_queries_and_recommendations_empty(client):
    create = client.post(
        "/api/v1/profiles",
        json={
            "name": "Frase",
            "domain": "frase.io",
            "industry": "SEO Content Tools",
            "description": "AI-powered content briefs and SEO research",
            "competitors": ["surferseo.com"],
        },
    )
    uuid = create.get_json()["profile_uuid"]

    queries = client.get(f"/api/v1/profiles/{uuid}/queries?min_score=0.5&page=1&per_page=10")
    assert queries.status_code == 200
    assert queries.get_json()["total"] == 0

    recs = client.get(f"/api/v1/profiles/{uuid}/recommendations")
    assert recs.status_code == 200
    assert recs.get_json()["total"] == 0


def test_full_pipeline_in_mock_mode(client):
    """End-to-end pipeline with no real API keys (MOCK_EXTERNAL_APIS)."""
    create = client.post(
        "/api/v1/profiles",
        json={
            "name": "Frase",
            "domain": "frase.io",
            "industry": "SEO Content Tools",
            "description": "AI-powered content briefs and SEO research",
            "competitors": ["surferseo.com", "clearscope.io"],
        },
    )
    assert create.status_code == 201
    uuid = create.get_json()["profile_uuid"]

    run = client.post(f"/api/v1/profiles/{uuid}/run")
    assert run.status_code == 200
    body = run.get_json()
    assert body["status"] == "completed"
    assert body["mock_mode"] is True
    assert body["queries_discovered"] >= 10
    assert body["queries_scored"] >= 10
    assert len(body["recommendations"]) >= 3
    assert len(body["top_opportunity_queries"]) == 3

    queries = client.get(f"/api/v1/profiles/{uuid}/queries?page=1&per_page=50")
    assert queries.status_code == 200
    assert queries.get_json()["total"] >= 10

    recs = client.get(f"/api/v1/profiles/{uuid}/recommendations")
    assert recs.status_code == 200
    assert recs.get_json()["total"] >= 3

    query_uuid = queries.get_json()["queries"][0]["query_uuid"]
    recheck = client.post(f"/api/v1/queries/{query_uuid}/recheck")
    assert recheck.status_code == 200
    assert recheck.get_json()["status"] == "updated"
