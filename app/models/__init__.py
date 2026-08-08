"""SQLAlchemy models for the AI Visibility Intelligence API."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class BusinessProfile(db.Model):
    __tablename__ = "business_profiles"

    uuid: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    domain: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    industry: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    competitors: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    pipeline_runs: Mapped[list[PipelineRun]] = relationship(
        back_populates="profile", cascade="all, delete-orphan"
    )
    queries: Mapped[list[DiscoveredQuery]] = relationship(
        back_populates="profile", cascade="all, delete-orphan"
    )
    recommendations: Mapped[list[ContentRecommendation]] = relationship(
        back_populates="profile", cascade="all, delete-orphan"
    )

    def to_dict(self, *, include_stats: bool = False) -> dict:
        payload = {
            "profile_uuid": self.uuid,
            "name": self.name,
            "domain": self.domain,
            "industry": self.industry,
            "description": self.description,
            "competitors": self.competitors or [],
            "status": self.status,
            "created_at": self.created_at.isoformat().replace("+00:00", "Z")
            if self.created_at
            else None,
            "updated_at": self.updated_at.isoformat().replace("+00:00", "Z")
            if self.updated_at
            else None,
        }
        if include_stats:
            queries = self.queries or []
            scores = [q.opportunity_score for q in queries if q.opportunity_score is not None]
            payload["stats"] = {
                "total_queries_discovered": len(queries),
                "avg_opportunity_score": round(sum(scores) / len(scores), 4) if scores else None,
                "visible_count": sum(1 for q in queries if q.domain_visible),
                "not_visible_count": sum(1 for q in queries if q.domain_visible is False),
            }
        return payload


class PipelineRun(db.Model):
    __tablename__ = "pipeline_runs"

    uuid: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    profile_uuid: Mapped[str] = mapped_column(
        String(36), ForeignKey("business_profiles.uuid"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="running")
    queries_discovered: Mapped[int] = mapped_column(Integer, default=0)
    queries_scored: Mapped[int] = mapped_column(Integer, default=0)
    tokens_used: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    correlation_id: Mapped[str] = mapped_column(String(36), default=new_uuid)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    profile: Mapped[BusinessProfile] = relationship(back_populates="pipeline_runs")
    queries: Mapped[list[DiscoveredQuery]] = relationship(back_populates="pipeline_run")
    recommendations: Mapped[list[ContentRecommendation]] = relationship(
        back_populates="pipeline_run"
    )

    def to_dict(self) -> dict:
        return {
            "run_uuid": self.uuid,
            "profile_uuid": self.profile_uuid,
            "status": self.status,
            "queries_discovered": self.queries_discovered,
            "queries_scored": self.queries_scored,
            "tokens_used": self.tokens_used,
            "error_message": self.error_message,
            "correlation_id": self.correlation_id,
            "started_at": self.started_at.isoformat().replace("+00:00", "Z")
            if self.started_at
            else None,
            "completed_at": self.completed_at.isoformat().replace("+00:00", "Z")
            if self.completed_at
            else None,
        }


class DiscoveredQuery(db.Model):
    __tablename__ = "discovered_queries"

    uuid: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    profile_uuid: Mapped[str] = mapped_column(
        String(36), ForeignKey("business_profiles.uuid"), nullable=False, index=True
    )
    run_uuid: Mapped[str] = mapped_column(
        String(36), ForeignKey("pipeline_runs.uuid"), nullable=False, index=True
    )
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    estimated_search_volume: Mapped[int | None] = mapped_column(Integer, nullable=True)
    competitive_difficulty: Mapped[int | None] = mapped_column(Integer, nullable=True)
    opportunity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    domain_visible: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    visibility_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    commercial_intent: Mapped[float | None] = mapped_column(Float, nullable=True)
    visibility_status: Mapped[str] = mapped_column(String(32), default="unknown", index=True)
    seed_keyword: Mapped[str | None] = mapped_column(String(255), nullable=True)
    discovered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    profile: Mapped[BusinessProfile] = relationship(back_populates="queries")
    pipeline_run: Mapped[PipelineRun] = relationship(back_populates="queries")
    recommendations: Mapped[list[ContentRecommendation]] = relationship(
        back_populates="target_query", cascade="all, delete-orphan"
    )

    def to_dict(self) -> dict:
        return {
            "query_uuid": self.uuid,
            "profile_uuid": self.profile_uuid,
            "run_uuid": self.run_uuid,
            "query_text": self.query_text,
            "estimated_search_volume": self.estimated_search_volume,
            "competitive_difficulty": self.competitive_difficulty,
            "opportunity_score": self.opportunity_score,
            "domain_visible": self.domain_visible,
            "visibility_position": self.visibility_position,
            "visibility_status": self.visibility_status,
            "commercial_intent": self.commercial_intent,
            "seed_keyword": self.seed_keyword,
            "discovered_at": self.discovered_at.isoformat().replace("+00:00", "Z")
            if self.discovered_at
            else None,
            "updated_at": self.updated_at.isoformat().replace("+00:00", "Z")
            if self.updated_at
            else None,
        }


class ContentRecommendation(db.Model):
    __tablename__ = "content_recommendations"

    uuid: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    profile_uuid: Mapped[str] = mapped_column(
        String(36), ForeignKey("business_profiles.uuid"), nullable=False, index=True
    )
    query_uuid: Mapped[str] = mapped_column(
        String(36), ForeignKey("discovered_queries.uuid"), nullable=False, index=True
    )
    run_uuid: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("pipeline_runs.uuid"), nullable=True, index=True
    )
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    target_keywords: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default="medium")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    profile: Mapped[BusinessProfile] = relationship(back_populates="recommendations")
    target_query: Mapped[DiscoveredQuery] = relationship(back_populates="recommendations")
    pipeline_run: Mapped[PipelineRun | None] = relationship(back_populates="recommendations")

    def to_dict(self) -> dict:
        return {
            "recommendation_uuid": self.uuid,
            "profile_uuid": self.profile_uuid,
            "target_query_uuid": self.query_uuid,
            "run_uuid": self.run_uuid,
            "content_type": self.content_type,
            "title": self.title,
            "rationale": self.rationale,
            "target_keywords": self.target_keywords or [],
            "priority": self.priority,
            "created_at": self.created_at.isoformat().replace("+00:00", "Z")
            if self.created_at
            else None,
        }
