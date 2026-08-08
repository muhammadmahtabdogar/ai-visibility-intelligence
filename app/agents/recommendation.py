"""Agent 3 — Content Recommendation Agent."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError as PydanticValidationError

from app.agents.base import BaseLLMClient, call_with_retries
from app.agents.scoring import ScoredQueryResult
from app.schemas import RecommendationAgentOutput
from app.utils.errors import AgentOutputError
from app.utils.json_parser import extract_json_payload
from app.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are the Content Recommendation Agent for an AI Visibility Intelligence platform.

Your job: given a brand profile and the highest-opportunity queries where the brand is NOT
appearing in search/AI answers, produce 3–5 specific, actionable content recommendations.

Each recommendation must:
- Map to exactly one of the provided gap queries (use the exact query_text).
- State a concrete content piece to create (not vague advice like "improve SEO").
- Explain WHY it closes the visibility gap for that query.
- List 3–8 target keywords/topics to cover.
- Assign priority: high / medium / low (prefer high for top opportunity scores).

Allowed content_type values ONLY:
blog_post, landing_page, faq, comparison_guide, case_study, video_script

Return ONLY valid JSON (no markdown):
{
  "recommendations": [
    {
      "target_query_text": "exact query from input",
      "content_type": "blog_post",
      "title": "Suggested publishable title",
      "rationale": "Why this content closes the gap…",
      "target_keywords": ["kw1", "kw2"],
      "priority": "high"
    }
  ]
}

Produce 3 to 5 recommendations. Prefer comparison_guide for vs-queries and landing_page
for category "best X" queries. Do not invent queries that were not provided.
"""


@dataclass
class RecommendationResultItem:
    target_query_text: str
    content_type: str
    title: str
    rationale: str
    target_keywords: list[str]
    priority: str


@dataclass
class RecommendationResult:
    recommendations: list[RecommendationResultItem] = field(default_factory=list)
    tokens_used: int = 0
    model: str = ""
    raw_response: str = ""


class ContentRecommendationAgent:
    """Generate actionable content ideas for not-visible high-opportunity queries."""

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
        gap_queries: list[ScoredQueryResult],
    ) -> RecommendationResult:
        if not gap_queries:
            return RecommendationResult(recommendations=[], tokens_used=0, model=self.model)

        # Cap context to the top opportunities
        top = sorted(gap_queries, key=lambda q: q.opportunity_score or 0, reverse=True)[:8]
        query_block = "\n".join(
            (
                f"- query_text: {q.query_text} | volume: {q.estimated_search_volume} | "
                f"difficulty: {q.competitive_difficulty} | opportunity: {q.opportunity_score} | "
                f"visible: {q.domain_visible}"
            )
            for q in top
        )
        competitor_list = ", ".join(competitors) if competitors else "(none)"

        user_prompt = f"""Brand profile:
Name: {name}
Domain: {domain}
Industry: {industry}
Description: {description}
Competitors: {competitor_list}

Gap queries (brand not visible / high opportunity):
{query_block}

Generate 3–5 content recommendations as JSON."""

        def parse(content: str) -> RecommendationAgentOutput:
            payload = extract_json_payload(content)
            try:
                return RecommendationAgentOutput.model_validate(payload)
            except PydanticValidationError as exc:
                raise AgentOutputError(
                    f"Recommendation schema validation failed: {exc}"
                ) from exc

        parsed, llm_response = call_with_retries(
            self.llm,
            system=SYSTEM_PROMPT,
            user=user_prompt,
            model=self.model,
            parse_fn=parse,
            temperature=0.4,
        )

        allowed_queries = {q.query_text.strip().lower() for q in top}
        items: list[RecommendationResultItem] = []
        for rec in parsed.recommendations:
            target = rec.target_query_text.strip()
            if target.lower() not in allowed_queries:
                # Soft-match: keep if substring overlap with a gap query
                match = next(
                    (q.query_text for q in top if target.lower() in q.query_text.lower()
                     or q.query_text.lower() in target.lower()),
                    None,
                )
                if not match:
                    logger.warning("recommendation_query_mismatch", target=target)
                    continue
                target = match

            items.append(
                RecommendationResultItem(
                    target_query_text=target,
                    content_type=rec.content_type,
                    title=rec.title.strip(),
                    rationale=rec.rationale.strip(),
                    target_keywords=[k.strip() for k in rec.target_keywords if k.strip()][:10],
                    priority=rec.priority,
                )
            )

        if not items:
            raise AgentOutputError("Recommendation agent returned no usable recommendations")

        logger.info(
            "recommendations_complete",
            count=len(items),
            tokens=llm_response.total_tokens,
            model=self.model,
        )
        return RecommendationResult(
            recommendations=items[:5],
            tokens_used=llm_response.total_tokens,
            model=self.model,
            raw_response=llm_response.content,
        )
