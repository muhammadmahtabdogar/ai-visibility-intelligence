"""Shared LLM client abstractions for OpenAI and Anthropic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.utils.errors import ExternalAPIError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str = ""

    @property
    def total_tokens(self) -> int:
        return (self.input_tokens or 0) + (self.output_tokens or 0)


class BaseLLMClient:
    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str):
        if not api_key:
            raise ExternalAPIError("OPENAI_API_KEY is required for OpenAI-backed agents")
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        try:
            response = self._client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:  # noqa: BLE001 — surface as API error
            raise ExternalAPIError(f"OpenAI request failed: {exc}") from exc

        choice = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            content=choice,
            model=model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            provider="openai",
        )


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str):
        if not api_key:
            raise ExternalAPIError("ANTHROPIC_API_KEY is required for Anthropic-backed agents")
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        try:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:  # noqa: BLE001
            raise ExternalAPIError(f"Anthropic request failed: {exc}") from exc

        text_parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        usage = response.usage
        return LLMResponse(
            content="\n".join(text_parts),
            model=model,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            provider="anthropic",
        )


def resolve_client(model: str, *, openai_key: str, anthropic_key: str) -> BaseLLMClient:
    """Pick provider from model name prefix / known families."""
    lowered = (model or "").lower()
    if lowered.startswith("claude") or "anthropic" in lowered:
        return AnthropicClient(anthropic_key)
    return OpenAIClient(openai_key)


def call_with_retries(
    client: BaseLLMClient,
    *,
    system: str,
    user: str,
    model: str,
    parse_fn,
    max_attempts: int = 2,
    temperature: float = 0.3,
) -> tuple[Any, LLMResponse]:
    """Call an LLM and parse structured output, retrying once on malformed JSON."""
    last_error: Exception | None = None
    total = LLMResponse(content="", model=model)
    repair_suffix = ""

    for attempt in range(1, max_attempts + 1):
        user_prompt = user + repair_suffix
        response = client.complete(
            system=system,
            user=user_prompt,
            model=model,
            temperature=temperature if attempt == 1 else 0.1,
        )
        total.input_tokens += response.input_tokens
        total.output_tokens += response.output_tokens
        total.content = response.content
        total.provider = response.provider
        try:
            parsed = parse_fn(response.content)
            return parsed, total
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning(
                "llm_parse_retry",
                attempt=attempt,
                error=str(exc),
                model=model,
            )
            repair_suffix = (
                "\n\nIMPORTANT: Your previous response was not valid JSON matching the "
                f"required schema. Error: {exc}. Return ONLY valid JSON with no markdown."
            )

    raise ExternalAPIError(
        f"LLM output could not be parsed after {max_attempts} attempts: {last_error}"
    )
