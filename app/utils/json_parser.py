"""JSON extraction and validation helpers for LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

from app.utils.errors import AgentOutputError


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_payload(text: str) -> Any:
    """Parse JSON from raw LLM text, tolerating markdown fences and prose wrappers."""
    if text is None:
        raise AgentOutputError("Empty LLM response")

    cleaned = text.strip()
    if not cleaned:
        raise AgentOutputError("Empty LLM response")

    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    # Prefer direct parse, then fall back to first {...} or [...] block
    candidates = [cleaned]
    obj_match = re.search(r"(\{[\s\S]*\})", cleaned)
    arr_match = re.search(r"(\[[\s\S]*\])", cleaned)
    if obj_match:
        candidates.append(obj_match.group(1))
    if arr_match:
        candidates.append(arr_match.group(1))

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue

    raise AgentOutputError(
        f"Failed to parse JSON from LLM output: {last_error}"
    ) from last_error


def require_keys(payload: dict, keys: list[str], *, context: str = "payload") -> None:
    missing = [k for k in keys if k not in payload]
    if missing:
        raise AgentOutputError(f"{context} missing required keys: {missing}")
