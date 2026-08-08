"""Agent 2 — Visibility Scoring Agent (DataForSEO + light LLM intent)."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError as PydanticValidationError

from app.agents.base import BaseLLMClient, call_with_retries
from app.agents.discovery import DiscoveredQueryResult
from app.schemas import ScoringIntentBatchOutput
from app.services.dataforseo import DataForSEOClient
from app.utils.errors import AgentOutputError, ExternalAPIError
from app.utils.json_parser import extract_json_payload
from app.utils.logging import get_logger
from app.utils.scoring import compute_opportunity_score, estimate_commercial_intent

logger = get_logger(__name__)

INTENT_SYSTEM_PROMPT = """You are the Visibility Scoring Agent's intent classifier.

Given a list of user questions, score commercial intent for each query on a 0.0–1.0 scale
and label the primary intent.

Definitions:
- 0.9–1.0: comparison, "best of", buying, alternatives, pricing decisions
- 0.6–0.8: tool/category evaluation with commercial undertones
- 0.3–0.5: how-to / informational with mild product relevance
- 0.0–0.2: purely navigational or unrelated

Return ONLY valid JSON:
{
  "intents": [
    {
      "query_text": "exact query string from input",
      "commercial_intent": 0.0,
      "intent_label": "commercial"
    }
  ]
}
intent_label must be one of: informational, commercial, transactional, navigational.
Include every input query exactly once.
"""


@dataclass
class ScoredQueryResult:
    query_text: str
    seed_keyword: str | None
    estimated_search_volume: int | None
    competitive_difficulty: int | None
    domain_visible: bool | None
    visibility_position: int | None
    commercial_intent: float
    opportunity_score: float
    visibility_status: str
    error: str | None = None


@dataclass
class ScoringResult:
    scored_queries: list[ScoredQueryResult] = field(default_factory=list)
    tokens_used: int = 0
    model: str = ""
    failures: int = 0


class VisibilityScoringAgent:
    """Score queries using real DataForSEO metrics + optional LLM intent enrichment."""

    def __init__(
        self,
        dataforseo: DataForSEOClient,
        llm: BaseLLMClient | None = None,
        model: str | None = None,
    ):
        self.dataforseo = dataforseo
        self.llm = llm
        self.model = model or "gpt-4o-mini"

    def run(
        self,
        *,
        domain: str,
        queries: list[DiscoveredQueryResult],
    ) -> ScoringResult:
        intent_map, tokens = self._classify_intents(queries)

        # Prefer seed keywords for volume lookup (closer to Google Ads keyword data)
        lookup_keys = []
        for q in queries:
            key = (q.seed_keyword or q.query_text or "").strip().lower()
            lookup_keys.append(key)

        metrics_by_keyword: dict = {}
        try:
            metrics_by_keyword = self.dataforseo.get_keyword_overview(lookup_keys)
        except ExternalAPIError as exc:
            logger.error("keyword_overview_failed", error=str(exc))
            # Continue — per-query SERP may still work; volume will be None

        scored: list[ScoredQueryResult] = []
        failures = 0

        for q in queries:
            seed = (q.seed_keyword or q.query_text or "").strip()
            lookup = seed.lower()
            try:
                metrics = metrics_by_keyword.get(lookup)
                # Fallback: try full query text if seed missed
                if metrics is None:
                    metrics = metrics_by_keyword.get(q.query_text.strip().lower())

                visibility = self.dataforseo.check_serp_visibility(q.query_text, domain)

                volume = metrics.search_volume if metrics else None
                difficulty = metrics.keyword_difficulty if metrics else None
                if difficulty is None and metrics and metrics.competition is not None:
                    difficulty = int(round(float(metrics.competition) * 100))

                # Prefer DataForSEO search intent when available, else LLM/heuristic
                commercial = intent_map.get(q.query_text.strip().lower())
                if commercial is None:
                    commercial = q.commercial_intent
                if commercial is None and metrics and metrics.main_intent:
                    commercial = {
                        "transactional": 0.95,
                        "commercial": 0.85,
                        "informational": 0.4,
                        "navigational": 0.2,
                    }.get(metrics.main_intent, 0.55)
                commercial = estimate_commercial_intent(q.query_text, commercial)

                if visibility.domain_visible:
                    status = "visible"
                elif visibility.domain_visible is False:
                    status = "not_visible"
                else:
                    status = "unknown"

                opportunity = compute_opportunity_score(
                    search_volume=volume,
                    competitive_difficulty=difficulty,
                    domain_visible=visibility.domain_visible,
                    visibility_position=visibility.visibility_position,
                    commercial_intent=commercial,
                    query_text=q.query_text,
                )

                scored.append(
                    ScoredQueryResult(
                        query_text=q.query_text,
                        seed_keyword=q.seed_keyword,
                        estimated_search_volume=volume if volume is not None else 0,
                        competitive_difficulty=difficulty if difficulty is not None else 50,
                        domain_visible=visibility.domain_visible,
                        visibility_position=visibility.visibility_position,
                        commercial_intent=commercial,
                        opportunity_score=opportunity,
                        visibility_status=status,
                    )
                )
            except Exception as exc:  # noqa: BLE001 — isolate per-query failures
                failures += 1
                logger.warning(
                    "score_query_failed",
                    query=q.query_text,
                    error=str(exc),
                )
                # Soft-fail with heuristic score so pipeline can continue
                commercial = estimate_commercial_intent(q.query_text, q.commercial_intent)
                scored.append(
                    ScoredQueryResult(
                        query_text=q.query_text,
                        seed_keyword=q.seed_keyword,
                        estimated_search_volume=0,
                        competitive_difficulty=50,
                        domain_visible=False,
                        visibility_position=None,
                        commercial_intent=commercial,
                        opportunity_score=compute_opportunity_score(
                            search_volume=0,
                            competitive_difficulty=50,
                            domain_visible=False,
                            commercial_intent=commercial,
                            query_text=q.query_text,
                        ),
                        visibility_status="unknown",
                        error=str(exc),
                    )
                )

        logger.info(
            "scoring_complete",
            scored=len(scored),
            failures=failures,
            tokens=tokens,
        )
        return ScoringResult(
            scored_queries=scored,
            tokens_used=tokens,
            model=self.model,
            failures=failures,
        )

    def score_single(self, *, domain: str, query_text: str, seed_keyword: str | None = None,
                     commercial_intent: float | None = None) -> ScoredQueryResult:
        """Re-score a single query (used by /recheck)."""
        discovered = DiscoveredQueryResult(
            query_text=query_text,
            seed_keyword=seed_keyword,
            commercial_intent=commercial_intent,
        )
        result = self.run(domain=domain, queries=[discovered])
        if not result.scored_queries:
            raise AgentOutputError("Recheck produced no scoring result")
        return result.scored_queries[0]

    def _classify_intents(
        self, queries: list[DiscoveredQueryResult]
    ) -> tuple[dict[str, float], int]:
        if not self.llm or not queries:
            return {}, 0

        lines = "\n".join(f"- {q.query_text}" for q in queries)
        user_prompt = f"Classify commercial intent for these queries:\n{lines}"

        def parse(content: str) -> ScoringIntentBatchOutput:
            payload = extract_json_payload(content)
            try:
                return ScoringIntentBatchOutput.model_validate(payload)
            except PydanticValidationError as exc:
                raise AgentOutputError(f"Intent schema validation failed: {exc}") from exc

        try:
            parsed, response = call_with_retries(
                self.llm,
                system=INTENT_SYSTEM_PROMPT,
                user=user_prompt,
                model=self.model,
                parse_fn=parse,
                temperature=0.1,
            )
        except Exception as exc:  # noqa: BLE001 — intent enrichment is optional
            logger.warning("intent_classification_skipped", error=str(exc))
            return {}, 0

        mapping = {
            item.query_text.strip().lower(): float(item.commercial_intent)
            for item in parsed.intents
            if item.query_text
        }
        return mapping, response.total_tokens
