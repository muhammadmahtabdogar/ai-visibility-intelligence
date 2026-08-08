"""DataForSEO client for keyword metrics and SERP visibility checks."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from app.utils.errors import ExternalAPIError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class KeywordMetrics:
    keyword: str
    search_volume: int | None
    competition: float | None
    keyword_difficulty: int | None
    main_intent: str | None
    cpc: float | None = None


@dataclass
class SerpVisibility:
    keyword: str
    domain_visible: bool
    visibility_position: int | None
    matched_domain: str | None = None
    organic_domains: list[str] | None = None


class DataForSEOClient:
    """Thin HTTP client around DataForSEO Labs + SERP endpoints."""

    def __init__(
        self,
        login: str,
        password: str,
        *,
        base_url: str = "https://api.dataforseo.com",
        location_code: int = 2840,
        language_code: str = "en",
        timeout: float = 60.0,
    ):
        if not login or not password:
            raise ExternalAPIError(
                "DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD are required for real SEO data"
            )
        self.base_url = base_url.rstrip("/")
        self.location_code = location_code
        self.language_code = language_code
        self.timeout = timeout
        token = base64.b64encode(f"{login}:{password}".encode()).decode()
        self._headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: list[dict[str, Any]]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=self._headers, json=payload)
        except httpx.HTTPError as exc:
            raise ExternalAPIError(f"DataForSEO request failed: {exc}") from exc

        if response.status_code >= 400:
            raise ExternalAPIError(
                f"DataForSEO HTTP {response.status_code}",
                details={"body": response.text[:500]},
            )

        data = response.json()
        status = data.get("status_code")
        if status and status >= 40000:
            raise ExternalAPIError(
                f"DataForSEO error: {data.get('status_message')}",
                details={"status_code": status},
            )
        return data

    def get_keyword_overview(self, keywords: list[str]) -> dict[str, KeywordMetrics]:
        """Batch keyword metrics via Labs Keyword Overview (real Google Ads data)."""
        # DataForSEO keyword field max ~80 chars / 10 words — truncate safely
        cleaned = []
        for kw in keywords:
            text = " ".join((kw or "").strip().split())[:80]
            if text:
                cleaned.append(text.lower())
        if not cleaned:
            return {}

        # Chunk to stay well under the 700 keyword limit
        results: dict[str, KeywordMetrics] = {}
        for i in range(0, len(cleaned), 100):
            chunk = cleaned[i : i + 100]
            data = self._post(
                "/v3/dataforseo_labs/google/keyword_overview/live",
                [
                    {
                        "keywords": chunk,
                        "location_code": self.location_code,
                        "language_code": self.language_code,
                        "include_serp_info": False,
                    }
                ],
            )
            tasks = data.get("tasks") or []
            for task in tasks:
                if task.get("status_code") and task["status_code"] >= 40000:
                    logger.warning(
                        "keyword_overview_task_error",
                        message=task.get("status_message"),
                        status=task.get("status_code"),
                    )
                    continue
                for result in task.get("result") or []:
                    for item in result.get("items") or []:
                        keyword = (item.get("keyword") or "").lower()
                        info = item.get("keyword_info") or {}
                        props = item.get("keyword_properties") or {}
                        intent = item.get("search_intent_info") or {}
                        competition = info.get("competition")
                        difficulty = props.get("keyword_difficulty")
                        if difficulty is None and competition is not None:
                            difficulty = int(round(float(competition) * 100))
                        results[keyword] = KeywordMetrics(
                            keyword=keyword,
                            search_volume=info.get("search_volume"),
                            competition=competition,
                            keyword_difficulty=difficulty,
                            main_intent=intent.get("main_intent"),
                            cpc=info.get("cpc"),
                        )
        return results

    def check_serp_visibility(self, keyword: str, target_domain: str) -> SerpVisibility:
        """Live Google organic SERP — check whether target_domain appears."""
        target = _normalize_domain(target_domain)
        data = self._post(
            "/v3/serp/google/organic/live/advanced",
            [
                {
                    "keyword": keyword[:700],
                    "location_code": self.location_code,
                    "language_code": self.language_code,
                    "depth": 20,
                    "device": "desktop",
                }
            ],
        )
        organic_domains: list[str] = []
        position: int | None = None
        matched: str | None = None

        for task in data.get("tasks") or []:
            for result in task.get("result") or []:
                for item in result.get("items") or []:
                    if item.get("type") != "organic":
                        continue
                    domain = _normalize_domain(item.get("domain") or item.get("url") or "")
                    if not domain:
                        continue
                    organic_domains.append(domain)
                    if position is None and _domains_match(domain, target):
                        position = item.get("rank_absolute") or item.get("rank_group")
                        matched = domain

        return SerpVisibility(
            keyword=keyword,
            domain_visible=position is not None,
            visibility_position=position,
            matched_domain=matched,
            organic_domains=organic_domains[:20],
        )


def _normalize_domain(value: str) -> str:
    raw = (value or "").strip().lower()
    if not raw:
        return ""
    if "://" not in raw and "/" not in raw:
        return raw.removeprefix("www.")
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.netloc or parsed.path.split("/")[0]).removeprefix("www.")
    return host


def _domains_match(candidate: str, target: str) -> bool:
    if not candidate or not target:
        return False
    return candidate == target or candidate.endswith(f".{target}") or target.endswith(
        f".{candidate}"
    )
