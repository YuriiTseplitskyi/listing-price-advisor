"""Asks the LLM for a final price and a short explanation in Ukrainian."""

from __future__ import annotations

from .client import LLMError, OpenAIChatClient
from .contracts import PricingLLMInput, PricingLLMOutput
from .prompts import OUTPUT_JSON_SCHEMA, build_messages


class PricingReasoner:
    def __init__(self, client: OpenAIChatClient | None = None) -> None:
        self.client = client or OpenAIChatClient()

    def analyze(self, request: PricingLLMInput) -> PricingLLMOutput:
        answer = self.client.chat_json_schema(
            messages=build_messages(request), json_schema=OUTPUT_JSON_SCHEMA
        )
        try:
            return PricingLLMOutput.from_dict(answer)
        except ValueError as exc:
            raise LLMError(str(exc)) from exc
