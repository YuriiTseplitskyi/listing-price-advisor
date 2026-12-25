"""A small client for OpenAI-compatible chat completions with a JSON schema."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class LLMError(RuntimeError):
    pass


def llm_enabled() -> bool:
    """True only when the user switched the LLM on and gave a key."""
    switched_on = os.getenv("PRICE_ADVISOR_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    return switched_on and bool(os.getenv("OPENAI_API_KEY", "").strip())


@dataclass(slots=True)
class OpenAIClientConfig:
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-5-mini"
    timeout_seconds: int = 60

    @classmethod
    def from_env(cls) -> OpenAIClientConfig:
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            timeout_seconds=int(os.getenv("OPENAI_TIMEOUT_SECONDS", "60")),
        )


class OpenAIChatClient:
    def __init__(self, config: OpenAIClientConfig | None = None) -> None:
        self.config = config or OpenAIClientConfig.from_env()

    def chat_json_schema(
        self,
        *,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        max_tokens: int = 4000,
        reasoning_effort: str = "minimal",
    ) -> dict[str, Any]:
        body = self._post_json(
            "/chat/completions",
            {
                "model": self.config.model,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                "response_format": {"type": "json_schema", "json_schema": json_schema},
            },
        )
        try:
            answer = json.loads(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMError("The LLM returned something other than the requested JSON.") from exc
        if not isinstance(answer, dict):
            raise LLMError("The LLM returned JSON that is not an object.")
        return answer

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.config.api_key:
            raise LLMError("OPENAI_API_KEY is not set.")
        request = urllib.request.Request(
            f"{self.config.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"The LLM request failed with HTTP {exc.code}.") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"The LLM request failed: {type(exc).__name__}.") from exc
