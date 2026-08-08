"""Pipeline orchestrator: Agent 1 → Agent 2 → Agent 3."""

from __future__ import annotations

from flask import current_app

from app.agents.base import BaseLLMClient, resolve_client
from app.agents.discovery import QueryDiscoveryAgent
from app.agents.recommendation import ContentRecommendationAgent
from app.agents.scoring import VisibilityScoringAgent
from app.extensions import db
from app.models import (
    BusinessProfile,
    ContentRecommendation,
    DiscoveredQuery,
    PipelineRun,
    utcnow,
)
from app.services.dataforseo import DataForSEOClient
from app.services.mocks import MockDataForSEOClient, MockLLMClient
from app.utils.errors import AppError, ExternalAPIError, NotFoundError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class PipelineOrchestrator:
    """Coordinates the three agents and persists results."""

    def __init__(self, app_config=None):
        self.config = app_config or current_app.config

    def _use_mocks(self) -> bool:
        if self.config.get("MOCK_EXTERNAL_APIS"):
            return True
        has_llm = bool(self.config.get("OPENAI_API_KEY")) or bool(
            self.config.get("ANTHROPIC_API_KEY")
        )
        has_seo = bool(self.config.get("DATAFORSEO_LOGIN")) and bool(
            self.config.get("DATAFORSEO_PASSWORD")
        )
        return not (has_llm and has_seo)

    def _build_llm(self, model: str) -> BaseLLMClient:
        if self._use_mocks():
            logger.warning("using_mock_llm", model=model)
            return MockLLMClient()
        return resolve_client(
            model,
            openai_key=self.config["OPENAI_API_KEY"],
            anthropic_key=self.config["ANTHROPIC_API_KEY"],
        )

    def _build_dataforseo(self):
        if self._use_mocks():
            return MockDataForSEOClient()
        return DataForSEOClient(
            self.config["DATAFORSEO_LOGIN"],
            self.config["DATAFORSEO_PASSWORD"],
            base_url=self.config["DATAFORSEO_BASE_URL"],
            location_code=self.config["DATAFORSEO_LOCATION_CODE"],
            language_code=self.config["DATAFORSEO_LANGUAGE_CODE"],
        )

    def run(self, profile_uuid: str) -> dict:
        profile = BusinessProfile.query.filter_by(uuid=profile_uuid).first()
        if not profile:
            raise NotFoundError(f"Profile {profile_uuid} not found")

        run = PipelineRun(
            profile_uuid=profile.uuid,
            status="running",
            started_at=utcnow(),
        )
        db.session.add(run)
        profile.status = "pipeline_running"
        db.session.commit()

        log = logger.bind(
            correlation_id=run.correlation_id,
            run_uuid=run.uuid,
            profile_uuid=profile.uuid,
        )
        using_mocks = self._use_mocks()
        log.info("pipeline_started", mock_mode=using_mocks)
        if using_mocks:
            log.warning(
                "mock_mode_active",
                message=(
                    "Running without live LLM/DataForSEO keys — set "
                    "MOCK_EXTERNAL_APIS=false and add keys for real providers"
                ),
            )

        tokens_total = 0
        try:
            # --- Agent 1: Discovery ---
            discovery_model = self.config["DISCOVERY_MODEL"]
            discovery_agent = QueryDiscoveryAgent(
                self._build_llm(discovery_model), discovery_model
            )
            discovery = discovery_agent.run(
                name=profile.name,
                domain=profile.domain,
                industry=profile.industry,
                description=profile.description,
                competitors=profile.competitors or [],
            )
            tokens_total += discovery.tokens_used
            run.queries_discovered = len(discovery.queries)
            db.session.commit()
            log.info("agent1_complete", queries=len(discovery.queries), tokens=discovery.tokens_used)

            # --- Agent 2: Scoring ---
            scoring_model = self.config["SCORING_MODEL"]
            scoring_agent = VisibilityScoringAgent(
                self._build_dataforseo(),
                llm=self._build_llm(scoring_model),
                model=scoring_model,
            )
            scoring = scoring_agent.run(domain=profile.domain, queries=discovery.queries)
            tokens_total += scoring.tokens_used
            run.queries_scored = len(scoring.scored_queries)
            db.session.commit()
            log.info(
                "agent2_complete",
                scored=len(scoring.scored_queries),
                failures=scoring.failures,
                tokens=scoring.tokens_used,
            )

            # Persist discovered + scored queries
            query_rows: list[DiscoveredQuery] = []
            for item in scoring.scored_queries:
                row = DiscoveredQuery(
                    profile_uuid=profile.uuid,
                    run_uuid=run.uuid,
                    query_text=item.query_text,
                    seed_keyword=item.seed_keyword,
                    estimated_search_volume=item.estimated_search_volume,
                    competitive_difficulty=item.competitive_difficulty,
                    opportunity_score=item.opportunity_score,
                    domain_visible=item.domain_visible,
                    visibility_position=item.visibility_position,
                    commercial_intent=item.commercial_intent,
                    visibility_status=item.visibility_status,
                    discovered_at=utcnow(),
                )
                db.session.add(row)
                query_rows.append(row)
            db.session.flush()

            text_to_uuid = {q.query_text.strip().lower(): q.uuid for q in query_rows}

            # --- Agent 3: Recommendations (gap queries only) ---
            gap_queries = [
                q
                for q in scoring.scored_queries
                if q.domain_visible is False or q.visibility_status == "not_visible"
            ]
            # If somehow everything is visible, still recommend on top opportunities
            if not gap_queries:
                gap_queries = sorted(
                    scoring.scored_queries,
                    key=lambda x: x.opportunity_score or 0,
                    reverse=True,
                )[:5]

            recommendation_model = self.config["RECOMMENDATION_MODEL"]
            recommendation_agent = ContentRecommendationAgent(
                self._build_llm(recommendation_model), recommendation_model
            )
            recommendations = recommendation_agent.run(
                name=profile.name,
                domain=profile.domain,
                industry=profile.industry,
                description=profile.description,
                competitors=profile.competitors or [],
                gap_queries=gap_queries,
            )
            tokens_total += recommendations.tokens_used
            log.info(
                "agent3_complete",
                count=len(recommendations.recommendations),
                tokens=recommendations.tokens_used,
            )

            recommendation_rows: list[ContentRecommendation] = []
            for rec in recommendations.recommendations:
                q_uuid = text_to_uuid.get(rec.target_query_text.strip().lower())
                if not q_uuid:
                    # Attach to highest opportunity gap query as fallback
                    q_uuid = query_rows[0].uuid if query_rows else None
                if not q_uuid:
                    continue
                row = ContentRecommendation(
                    profile_uuid=profile.uuid,
                    query_uuid=q_uuid,
                    run_uuid=run.uuid,
                    content_type=rec.content_type,
                    title=rec.title,
                    rationale=rec.rationale,
                    target_keywords=rec.target_keywords,
                    priority=rec.priority,
                )
                db.session.add(row)
                recommendation_rows.append(row)

            run.status = "completed"
            run.tokens_used = tokens_total
            run.completed_at = utcnow()
            profile.status = "active"
            db.session.commit()

            top_queries = sorted(
                query_rows,
                key=lambda q: q.opportunity_score or 0,
                reverse=True,
            )[:3]

            log.info("pipeline_completed", tokens=tokens_total)
            return {
                "run_uuid": run.uuid,
                "profile_uuid": profile.uuid,
                "status": run.status,
                "correlation_id": run.correlation_id,
                "queries_discovered": run.queries_discovered,
                "queries_scored": run.queries_scored,
                "tokens_used": tokens_total,
                "mock_mode": using_mocks,
                "top_opportunity_queries": [q.to_dict() for q in top_queries],
                "recommendations": [r.to_dict() for r in recommendation_rows],
                "started_at": run.started_at.isoformat().replace("+00:00", "Z")
                if run.started_at
                else None,
                "completed_at": run.completed_at.isoformat().replace("+00:00", "Z")
                if run.completed_at
                else None,
            }

        except Exception as exc:  # noqa: BLE001
            db.session.rollback()
            # Re-fetch run after rollback
            run = PipelineRun.query.filter_by(uuid=run.uuid).first()
            if run:
                run.status = "failed"
                run.error_message = str(exc)
                run.tokens_used = tokens_total
                run.completed_at = utcnow()
                db.session.add(run)
            profile = BusinessProfile.query.filter_by(uuid=profile_uuid).first()
            if profile:
                profile.status = "error"
                db.session.add(profile)
            db.session.commit()
            log.exception("pipeline_failed", error=str(exc))
            if isinstance(exc, AppError):
                raise
            raise ExternalAPIError(f"Pipeline failed: {exc}") from exc

    def recheck_query(self, query_uuid: str) -> dict:
        query = DiscoveredQuery.query.filter_by(uuid=query_uuid).first()
        if not query:
            raise NotFoundError(f"Query {query_uuid} not found")

        profile = BusinessProfile.query.filter_by(uuid=query.profile_uuid).first()
        if not profile:
            raise NotFoundError("Parent profile not found")

        scoring_model = self.config["SCORING_MODEL"]
        agent = VisibilityScoringAgent(
            self._build_dataforseo(),
            llm=self._build_llm(scoring_model),
            model=scoring_model,
        )
        result = agent.score_single(
            domain=profile.domain,
            query_text=query.query_text,
            seed_keyword=query.seed_keyword,
            commercial_intent=query.commercial_intent,
        )

        query.estimated_search_volume = result.estimated_search_volume
        query.competitive_difficulty = result.competitive_difficulty
        query.domain_visible = result.domain_visible
        query.visibility_position = result.visibility_position
        query.commercial_intent = result.commercial_intent
        query.opportunity_score = result.opportunity_score
        query.visibility_status = result.visibility_status
        query.updated_at = utcnow()
        db.session.commit()

        return query.to_dict()
