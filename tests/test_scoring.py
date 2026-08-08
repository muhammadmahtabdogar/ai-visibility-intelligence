"""Unit tests for opportunity score formula and JSON parsing."""

from app.utils.json_parser import extract_json_payload
from app.utils.scoring import (
    compute_opportunity_score,
    difficulty_gap,
    normalize_search_volume,
    visibility_gap,
)


def test_normalize_search_volume_bounds():
    assert normalize_search_volume(None) == 0.0
    assert normalize_search_volume(0) == 0.0
    assert 0 < normalize_search_volume(100) < normalize_search_volume(10_000)
    assert normalize_search_volume(100_000) == 1.0


def test_difficulty_and_visibility_gaps():
    assert difficulty_gap(0) == 1.0
    assert difficulty_gap(100) == 0.0
    assert visibility_gap(False) == 1.0
    assert visibility_gap(True, position=1) < visibility_gap(True, position=15)


def test_opportunity_score_prefers_high_volume_not_visible():
    high = compute_opportunity_score(
        search_volume=12_000,
        competitive_difficulty=40,
        domain_visible=False,
        commercial_intent=0.9,
        query_text="best seo content tool",
    )
    low = compute_opportunity_score(
        search_volume=50,
        competitive_difficulty=90,
        domain_visible=True,
        visibility_position=1,
        commercial_intent=0.3,
        query_text="what is seo",
    )
    assert 0.0 <= low < high <= 1.0


def test_extract_json_from_fenced_output():
    raw = """Sure! Here you go:
```json
{"queries": [{"query_text": "best seo tool", "commercial_intent": 0.9}]}
```
"""
    payload = extract_json_payload(raw)
    assert payload["queries"][0]["query_text"] == "best seo tool"
