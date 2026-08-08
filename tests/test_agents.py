"""Unit tests for agent logic with mocked LLM / DataForSEO responses."""

from __future__ import annotations

import json

import pytest

from app.agents.base import LLMResponse
from app.agents.discovery import DiscoveredQueryResult, QueryDiscoveryAgent
from app.agents.recommendation import ContentRecommendationAgent
from app.agents.scoring import ScoredQueryResult, VisibilityScoringAgent
from app.services.dataforseo import KeywordMetrics, SerpVisibility
from app.utils.errors import AgentOutputError


class FakeLLM:
    def __init__(self, payloads: list[str]):
        self.payloads = list(payloads)
        self.calls = 0

    def complete(self, *, system, user, model, temperature=0.3, max_tokens=4096):
        content = self.payloads[min(self.calls, len(self.payloads) - 1)]
        self.calls += 1
        return LLMResponse(
            content=content,
            model=model,
            input_tokens=10,
            output_tokens=20,
            provider="fake",
        )


class FakeDataForSEO:
    def get_keyword_overview(self, keywords):
        return {
            kw: KeywordMetrics(
                keyword=kw,
                search_volume=1200,
                competition=0.62,
                keyword_difficulty=62,
                main_intent="commercial",
            )
            for kw in keywords
        }

    def check_serp_visibility(self, keyword, target_domain):
        visible = "surfer" in keyword.lower()
        return SerpVisibility(
            keyword=keyword,
            domain_visible=visible,
            visibility_position=3 if visible else None,
            matched_domain=target_domain if visible else None,
        )


def test_discovery_agent_parses_valid_json():
    payload = {
        "queries": [
            {
                "query_text": f"What is the best SEO content tool option {i}?",
                "seed_keyword": "best seo content tool",
                "commercial_intent": 0.9,
                "rationale": "High commercial intent category query",
            }
            for i in range(12)
        ]
    }
    agent = QueryDiscoveryAgent(FakeLLM([json.dumps(payload)]), model="gpt-4o")
    result = agent.run(
        name="Surfer SEO",
        domain="surferseo.com",
        industry="SEO Software",
        description="AI-powered SEO content optimization tool",
        competitors=["clearscope.io"],
    )
    assert len(result.queries) == 12
    assert result.tokens_used == 30


def test_discovery_agent_retries_on_malformed_then_succeeds():
    good = {
        "queries": [
            {
                "query_text": f"Best AI SEO tool number {i}",
                "seed_keyword": "best ai seo tool",
                "commercial_intent": 0.8,
            }
            for i in range(10)
        ]
    }
    llm = FakeLLM(["not-json{{{", json.dumps(good)])
    agent = QueryDiscoveryAgent(llm, model="gpt-4o")
    result = agent.run(
        name="Frase",
        domain="frase.io",
        industry="SEO",
        description="Content briefs",
        competitors=[],
    )
    assert len(result.queries) == 10
    assert llm.calls == 2


def test_discovery_agent_fails_after_retries():
    agent = QueryDiscoveryAgent(FakeLLM(["bad", "still-bad"]), model="gpt-4o")
    with pytest.raises(Exception):
        agent.run(
            name="X",
            domain="x.com",
            industry="Y",
            description="Z",
            competitors=[],
        )


def test_scoring_agent_uses_dataforseo_and_computes_scores():
    queries = [
        DiscoveredQueryResult(
            query_text="What is the best AI tool for writing SEO content briefs?",
            seed_keyword="best ai seo content brief tool",
            commercial_intent=0.9,
        ),
        DiscoveredQueryResult(
            query_text="Surfer SEO review",
            seed_keyword="surfer seo review",
            commercial_intent=0.7,
        ),
    ]
    # Intent LLM returns empty intents → falls back to discovery commercial_intent
    intent_payload = {"intents": []}
    agent = VisibilityScoringAgent(
        FakeDataForSEO(),
        llm=FakeLLM([json.dumps(intent_payload)]),
        model="gpt-4o-mini",
    )
    result = agent.run(domain="frase.io", queries=queries)
    assert len(result.scored_queries) == 2
    assert result.scored_queries[0].estimated_search_volume == 1200
    assert result.scored_queries[0].competitive_difficulty == 62
    assert result.scored_queries[0].domain_visible is False
    assert 0.0 <= result.scored_queries[0].opportunity_score <= 1.0
    assert result.scored_queries[1].domain_visible is True


def test_recommendation_agent_maps_to_gap_queries():
    gaps = [
        ScoredQueryResult(
            query_text="Frase vs Surfer SEO — which is better for content teams?",
            seed_keyword="frase vs surfer seo",
            estimated_search_volume=800,
            competitive_difficulty=55,
            domain_visible=False,
            visibility_position=None,
            commercial_intent=0.95,
            opportunity_score=0.81,
            visibility_status="not_visible",
        ),
        ScoredQueryResult(
            query_text="What is the best AI tool for writing SEO content briefs?",
            seed_keyword="best ai seo content brief",
            estimated_search_volume=1200,
            competitive_difficulty=62,
            domain_visible=False,
            visibility_position=None,
            commercial_intent=0.9,
            opportunity_score=0.78,
            visibility_status="not_visible",
        ),
        ScoredQueryResult(
            query_text="How do I use AI to speed up keyword research?",
            seed_keyword="ai keyword research",
            estimated_search_volume=500,
            competitive_difficulty=40,
            domain_visible=False,
            visibility_position=None,
            commercial_intent=0.6,
            opportunity_score=0.7,
            visibility_status="not_visible",
        ),
    ]
    payload = {
        "recommendations": [
            {
                "target_query_text": gaps[0].query_text,
                "content_type": "comparison_guide",
                "title": "Frase vs Surfer SEO for Content Teams",
                "rationale": "Directly answers the comparison query where Frase is absent.",
                "target_keywords": ["frase vs surfer", "content brief tool", "ai content optimization"],
                "priority": "high",
            },
            {
                "target_query_text": gaps[1].query_text,
                "content_type": "blog_post",
                "title": "Best AI Tools for SEO Content Briefs in 2025",
                "rationale": "Targets the high-volume best-of query gap.",
                "target_keywords": ["ai content brief", "seo brief tool"],
                "priority": "high",
            },
            {
                "target_query_text": gaps[2].query_text,
                "content_type": "faq",
                "title": "Using AI to Speed Up Keyword Research",
                "rationale": "Captures informational demand adjacent to product usage.",
                "target_keywords": ["ai keyword research", "keyword research workflow"],
                "priority": "medium",
            },
        ]
    }
    agent = ContentRecommendationAgent(FakeLLM([json.dumps(payload)]), model="claude-test")
    result = agent.run(
        name="Frase",
        domain="frase.io",
        industry="SEO Content Tools",
        description="AI-powered content briefs",
        competitors=["surferseo.com"],
        gap_queries=gaps,
    )
    assert len(result.recommendations) == 3
    assert result.recommendations[0].priority == "high"
    assert "frase vs surfer" in result.recommendations[0].target_keywords


def test_recommendation_agent_rejects_empty_usable_output():
    payload = {
        "recommendations": [
            {
                "target_query_text": "totally unrelated query that was never provided",
                "content_type": "blog_post",
                "title": "Something",
                "rationale": "Does not map to any gap query at all.",
                "target_keywords": ["x"],
                "priority": "low",
            }
        ]
    }
    agent = ContentRecommendationAgent(FakeLLM([json.dumps(payload)]), model="claude-test")
    with pytest.raises(AgentOutputError):
        agent.run(
            name="Frase",
            domain="frase.io",
            industry="SEO",
            description="x",
            competitors=[],
            gap_queries=[
                ScoredQueryResult(
                    query_text="Best AI SEO tool",
                    seed_keyword="best ai seo tool",
                    estimated_search_volume=100,
                    competitive_difficulty=50,
                    domain_visible=False,
                    visibility_position=None,
                    commercial_intent=0.8,
                    opportunity_score=0.7,
                    visibility_status="not_visible",
                )
            ],
        )
