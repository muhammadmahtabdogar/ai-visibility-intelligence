"""Deterministic mock LLM + DataForSEO providers for key-free local demos.

Enable with MOCK_EXTERNAL_APIS=true (or leave keys empty — pipeline auto-falls back).
These produce schema-valid agent outputs so the full API can be exercised end-to-end
without OpenAI, Anthropic, or DataForSEO credentials.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from app.agents.base import BaseLLMClient, LLMResponse
from app.services.dataforseo import KeywordMetrics, SerpVisibility
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _stable_int(text: str, *, lo: int, hi: int) -> int:
    digest = hashlib.sha256(text.encode()).hexdigest()
    value = int(digest[:8], 16)
    return lo + (value % (hi - lo + 1))


def _extract_field(user: str, label: str) -> str:
    match = re.search(rf"{label}:\s*(.+)", user, re.IGNORECASE)
    return match.group(1).strip() if match else ""


class MockLLMClient(BaseLLMClient):
    """Returns structured JSON matching each agent's expected schema."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        system_l = system.lower()
        if "query discovery agent" in system_l:
            payload = self._discovery(user)
        elif "intent classifier" in system_l or "visibility scoring agent" in system_l:
            payload = self._intents(user)
        elif "content recommendation agent" in system_l:
            payload = self._recommendations(user)
        else:
            payload = {"ok": True}

        content = json.dumps(payload)
        logger.info("mock_llm_complete", model=model, bytes=len(content))
        return LLMResponse(
            content=content,
            model=model or "mock-llm",
            input_tokens=120,
            output_tokens=max(80, len(content) // 4),
            provider="mock",
        )

    def _discovery(self, user: str) -> dict[str, Any]:
        name = _extract_field(user, "Brand name") or "Brand"
        industry = _extract_field(user, "Industry") or "software"
        competitors_raw = _extract_field(user, "Competitors")
        competitors = [
            c.strip()
            for c in competitors_raw.replace("(none provided)", "").split(",")
            if c.strip()
        ]
        competitor = competitors[0] if competitors else "a competitor"
        competitor_brand = competitor.split(".")[0].replace("-", " ").title()

        templates = [
            (f"What is the best {industry} tool for growing teams?", f"best {industry} tool", 0.92),
            (f"{name} vs {competitor_brand} — which is better?", f"{name} vs {competitor_brand}".lower(), 0.95),
            (f"Best alternatives to {competitor_brand} in {industry}", f"alternatives to {competitor_brand}".lower(), 0.9),
            (f"How does {name} help with {industry.lower()} workflows?", f"{name} {industry} workflow".lower(), 0.75),
            (f"Is {name} worth it for small businesses?", f"{name} review".lower(), 0.85),
            (f"How do I choose a {industry.lower()} platform in 2025?", f"choose {industry} platform".lower(), 0.8),
            (f"{competitor_brand} pricing vs {name}", f"{competitor_brand} vs {name} pricing".lower(), 0.93),
            (f"What is the best AI tool for {industry.lower()}?", f"best ai {industry} tool".lower(), 0.9),
            (f"How to improve results with {name}", f"{name} tips".lower(), 0.65),
            (f"{name} features compared to {competitor_brand}", f"{name} features".lower(), 0.88),
            (f"Top {industry.lower()} software for content teams", f"top {industry} software".lower(), 0.87),
            (f"Does {name} integrate with my existing stack?", f"{name} integrations".lower(), 0.7),
            (f"Cheapest {industry.lower()} tools like {name}", f"cheap {industry} tools".lower(), 0.82),
            (f"How to migrate from {competitor_brand} to {name}", f"migrate to {name}".lower(), 0.78),
        ]
        queries = []
        for text, seed, intent in templates:
            queries.append(
                {
                    "query_text": text,
                    "seed_keyword": seed[:80],
                    "commercial_intent": intent,
                    "rationale": f"Commercially relevant {industry} query for {name}",
                }
            )
        return {"queries": queries}

    def _intents(self, user: str) -> dict[str, Any]:
        lines = re.findall(r"^-\s*(.+)$", user, re.MULTILINE)
        intents = []
        for line in lines:
            q = line.strip()
            score = 0.9 if re.search(r"\b(best|vs|versus|alternative|pricing|worth)\b", q, re.I) else 0.6
            label = "commercial" if score >= 0.8 else "informational"
            intents.append(
                {
                    "query_text": q,
                    "commercial_intent": score,
                    "intent_label": label,
                }
            )
        return {"intents": intents}

    def _recommendations(self, user: str) -> dict[str, Any]:
        name = _extract_field(user, "Name") or "Brand"
        queries = re.findall(r"query_text:\s*(.+?)\s*\|", user)
        if not queries:
            queries = ["Best tool in category"]
        recommendations = []
        types = ["comparison_guide", "blog_post", "landing_page", "faq", "case_study"]
        for idx, q in enumerate(queries[:5]):
            q = q.strip()
            content_type = types[idx % len(types)]
            if "vs" in q.lower() or "versus" in q.lower():
                content_type = "comparison_guide"
            recommendations.append(
                {
                    "target_query_text": q,
                    "content_type": content_type,
                    "title": f"{name}: {q[:80]}",
                    "rationale": (
                        f"Create focused content that directly answers '{q}' so {name} "
                        "appears in AI and search answers where it is currently absent."
                    ),
                    "target_keywords": [
                        w.lower()
                        for w in re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", q)[:6]
                    ]
                    or [name.lower(), "guide"],
                    "priority": "high" if idx < 2 else "medium",
                }
            )
        return {"recommendations": recommendations or [
            {
                "target_query_text": queries[0],
                "content_type": "blog_post",
                "title": f"How {name} Wins Category Queries",
                "rationale": "Addresses the top opportunity gap with authoritative content.",
                "target_keywords": [name.lower(), "guide", "comparison"],
                "priority": "high",
            }
        ]}


class MockDataForSEOClient:
    """Deterministic stand-in for keyword overview + SERP visibility."""

    def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
        logger.warning("using_mock_dataforseo")

    def get_keyword_overview(self, keywords: list[str]) -> dict[str, KeywordMetrics]:
        results: dict[str, KeywordMetrics] = {}
        for kw in keywords:
            key = (kw or "").strip().lower()
            if not key:
                continue
            volume = _stable_int(key, lo=50, hi=18_000)
            difficulty = _stable_int(key + ":diff", lo=20, hi=85)
            results[key] = KeywordMetrics(
                keyword=key,
                search_volume=volume,
                competition=round(difficulty / 100.0, 2),
                keyword_difficulty=difficulty,
                main_intent="commercial" if difficulty > 50 else "informational",
                cpc=round(_stable_int(key + ":cpc", lo=50, hi=900) / 100.0, 2),
            )
        return results

    def check_serp_visibility(self, keyword: str, target_domain: str) -> SerpVisibility:
        brand = (target_domain or "").split(".")[0].lower()
        visible = bool(brand) and brand in (keyword or "").lower()
        position = _stable_int(keyword + target_domain, lo=2, hi=8) if visible else None
        return SerpVisibility(
            keyword=keyword,
            domain_visible=visible,
            visibility_position=position,
            matched_domain=target_domain if visible else None,
            organic_domains=[target_domain] if visible else ["example.com", "competitor.com"],
        )
