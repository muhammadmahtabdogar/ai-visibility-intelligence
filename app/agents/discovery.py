"""Agent 1 — Query Discovery Agent."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError as PydanticValidationError

from app.agents.base import BaseLLMClient, call_with_retries
from app.schemas import DiscoveryAgentOutput
from app.utils.errors import AgentOutputError
from app.utils.json_parser import extract_json_payload
from app.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are the Query Discovery Agent for an AI Visibility Intelligence platform.

Your job: given a business profile, invent 12–18 realistic natural-language questions that
real users would ask AI assistants (ChatGPT, Claude, Perplexity, Gemini) when researching
products or services in this competitive space.

Constraints:
- Questions must be commercially relevant (buying, comparing, evaluating tools/services).
- Mix query types: "best X", "X vs Y", "alternatives to Z", "how to … with …", pricing/fit.
- Include at least 2 queries that explicitly mention the brand OR a named competitor.
- Include at least 2 comparison queries (vs / versus / compare).
- Keep each query under 120 characters. Sound like a real person, not keyword stuffing.
- Do NOT invent fake product names outside the provided brand/competitors/industry.
- Prefer English unless the profile clearly indicates otherwise.

Output requirements:
- Return ONLY valid JSON (no markdown fences, no commentary).
- Exact schema:
{
  "queries": [
    {
      "query_text": "string",
      "seed_keyword": "short keyword phrase used for search-volume lookup",
      "commercial_intent": 0.0,
      "rationale": "one sentence why this query matters for the brand"
    }
  ]
}
- commercial_intent must be a float from 0.0 to 1.0 (1.0 = strong purchase/comparison intent).
- seed_keyword should be a shorter Google-searchable phrase derived from the question
  (e.g. query "What is the best SEO content tool?" → seed_keyword "best seo content tool").
- Produce between 12 and 18 queries. Deduplicate near-identical phrasing.
"""


@dataclass
class DiscoveredQueryResult:
    query_text: str
    seed_keyword: str | None = None
    commercial_intent: float | None = None
    rationale: str | None = None


@dataclass
class DiscoveryResult:
    queries: list[DiscoveredQueryResult] = field(default_factory=list)
    tokens_used: int = 0
    model: str = ""
    raw_response: str = ""


class QueryDiscoveryAgent:
    """Generate commercially relevant AI-assistant questions for a business profile."""

    def __init__(self, llm: BaseLLMClient, model: str):
        self.llm = llm
        self.model = model

    def run(
        self,
        *,
        name: str,
        domain: str,
        industry: str,
        description: str,
        competitors: list[str],
    ) -> DiscoveryResult:
        competitor_list = ", ".join(competitors) if competitors else "(none provided)"
        user_prompt = f"""Discover high-value AI-assistant queries for this business:

Brand name: {name}
Domain: {domain}
Industry: {industry}
Description: {description}
Competitors: {competitor_list}

Return JSON with 12–18 queries following the schema exactly."""

        def parse(content: str) -> DiscoveryAgentOutput:
            payload = extract_json_payload(content)
            try:
                return DiscoveryAgentOutput.model_validate(payload)
            except PydanticValidationError as exc:
                raise AgentOutputError(f"Discovery schema validation failed: {exc}") from exc

        parsed, llm_response = call_with_retries(
            self.llm,
            system=SYSTEM_PROMPT,
            user=user_prompt,
            model=self.model,
            parse_fn=parse,
            temperature=0.5,
        )

        queries = [
            DiscoveredQueryResult(
                query_text=q.query_text.strip(),
                seed_keyword=(q.seed_keyword or "").strip() or None,
                commercial_intent=q.commercial_intent,
                rationale=q.rationale,
            )
            for q in parsed.queries
            if q.query_text and q.query_text.strip()
        ]

        # Deduplicate by lowercased text
        seen: set[str] = set()
        unique: list[DiscoveredQueryResult] = []
        for q in queries:
            key = q.query_text.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(q)

        if len(unique) < 5:
            raise AgentOutputError(
                f"Discovery agent returned too few usable queries ({len(unique)})"
            )

        logger.info(
            "discovery_complete",
            count=len(unique),
            tokens=llm_response.total_tokens,
            model=self.model,
        )
        return DiscoveryResult(
            queries=unique[:20],
            tokens_used=llm_response.total_tokens,
            model=self.model,
            raw_response=llm_response.content,
        )
