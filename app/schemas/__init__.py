"""Pydantic request/response validation schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProfileCreateSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=255)
    domain: str = Field(..., min_length=1, max_length=255)
    industry: str = Field(..., min_length=1, max_length=255)
    description: str = Field(..., min_length=1, max_length=5000)
    competitors: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("domain", "competitors", mode="before")
    @classmethod
    def normalize_domains(cls, value):
        if isinstance(value, str):
            return value.strip().lower().removeprefix("https://").removeprefix("http://").removeprefix("www.").rstrip("/")
        if isinstance(value, list):
            cleaned = []
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    continue
                cleaned.append(
                    item.strip()
                    .lower()
                    .removeprefix("https://")
                    .removeprefix("http://")
                    .removeprefix("www.")
                    .rstrip("/")
                )
            return cleaned
        return value


class DiscoveredQueryLLMSchema(BaseModel):
    query_text: str = Field(..., min_length=5, max_length=500)
    seed_keyword: str | None = None
    commercial_intent: float | None = Field(default=None, ge=0, le=1)
    rationale: str | None = None


class DiscoveryAgentOutput(BaseModel):
    queries: list[DiscoveredQueryLLMSchema] = Field(..., min_length=1, max_length=25)


class QueryIntentLLMSchema(BaseModel):
    query_text: str
    commercial_intent: float = Field(..., ge=0, le=1)
    intent_label: Literal["informational", "commercial", "transactional", "navigational"] | None = None


class ScoringIntentBatchOutput(BaseModel):
    intents: list[QueryIntentLLMSchema] = Field(default_factory=list)


class RecommendationLLMSchema(BaseModel):
    target_query_text: str
    content_type: Literal[
        "blog_post", "landing_page", "faq", "comparison_guide", "case_study", "video_script"
    ]
    title: str = Field(..., min_length=5, max_length=512)
    rationale: str = Field(..., min_length=10)
    target_keywords: list[str] = Field(..., min_length=1, max_length=15)
    priority: Literal["high", "medium", "low"] = "medium"


class RecommendationAgentOutput(BaseModel):
    recommendations: list[RecommendationLLMSchema] = Field(..., min_length=1, max_length=10)
