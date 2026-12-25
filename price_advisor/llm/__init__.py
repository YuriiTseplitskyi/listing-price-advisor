"""Optional seller-facing explanation written by an LLM. Off by default."""

from .client import LLMError, OpenAIChatClient, OpenAIClientConfig, llm_enabled
from .contracts import Comparable, FeatureImpact, FeatureReason, PricingLLMInput, PricingLLMOutput
from .prompts import OUTPUT_JSON_SCHEMA, build_messages
from .reasoner import PricingReasoner

__all__ = [
    "OUTPUT_JSON_SCHEMA",
    "Comparable",
    "FeatureImpact",
    "FeatureReason",
    "LLMError",
    "OpenAIChatClient",
    "OpenAIClientConfig",
    "PricingLLMInput",
    "PricingLLMOutput",
    "PricingReasoner",
    "build_messages",
    "llm_enabled",
]
