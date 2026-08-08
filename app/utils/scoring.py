"""Opportunity score formula and related helpers."""

from __future__ import annotations

import math
import re


def normalize_search_volume(volume: int | None, *, cap: int = 100_000) -> float:
    """Log-normalize search volume into [0, 1].

    Raw volume is heavily skewed; log10 compresses that so a jump from
    100 → 1,000 matters similarly to 10,000 → 100,000.
    """
    if volume is None or volume <= 0:
        return 0.0
    return min(math.log10(volume + 1) / math.log10(cap + 1), 1.0)


def difficulty_gap(difficulty: int | None) -> float:
    """Lower competitive difficulty → higher opportunity (easier to capture)."""
    if difficulty is None:
        return 0.5
    clamped = max(0, min(100, int(difficulty)))
    return 1.0 - (clamped / 100.0)


def visibility_gap(domain_visible: bool | None, position: int | None = None) -> float:
    """Not appearing at all is the maximum gap; deep rankings still leave room."""
    if domain_visible is False or domain_visible is None:
        return 1.0
    if position is None:
        return 0.2
    if position <= 3:
        return 0.05
    if position <= 10:
        return 0.25
    return 0.55


_COMMERCIAL_PATTERNS = [
    (re.compile(r"\b(best|top|vs|versus|compare|comparison|alternative|alternatives)\b", re.I), 1.0),
    (re.compile(r"\b(pricing|price|cost|cheap|affordable|tool|software|platform)\b", re.I), 0.85),
    (re.compile(r"\b(how to|guide|what is|what are|explain)\b", re.I), 0.45),
]


def estimate_commercial_intent(query_text: str, llm_score: float | None = None) -> float:
    """Prefer LLM-provided intent when present; otherwise heuristic from phrasing."""
    if llm_score is not None:
        return max(0.0, min(1.0, float(llm_score)))
    for pattern, score in _COMMERCIAL_PATTERNS:
        if pattern.search(query_text or ""):
            return score
    return 0.55


def compute_opportunity_score(
    *,
    search_volume: int | None,
    competitive_difficulty: int | None,
    domain_visible: bool | None,
    visibility_position: int | None = None,
    commercial_intent: float | None = None,
    query_text: str = "",
) -> float:
    """Multi-factor opportunity score in [0.0, 1.0].

    Formula (weights sum to 1.0):
        0.35 * volume_norm
      + 0.25 * difficulty_gap
      + 0.30 * visibility_gap
      + 0.10 * commercial_intent

    Rationale:
    - Visibility gap is weighted heavily because the product's job is closing
      AI/SERP gaps where the brand is absent.
    - Volume matters but is log-scaled so mega-head terms don't dominate.
    - Difficulty rewards queries that are realistically winnable.
    - Commercial intent lightly boosts comparison / "best of" queries.
    """
    intent = estimate_commercial_intent(query_text, commercial_intent)
    raw = (
        0.35 * normalize_search_volume(search_volume)
        + 0.25 * difficulty_gap(competitive_difficulty)
        + 0.30 * visibility_gap(domain_visible, visibility_position)
        + 0.10 * intent
    )
    return round(max(0.0, min(1.0, raw)), 4)
