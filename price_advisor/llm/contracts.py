"""What the LLM receives and what it must return."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Comparable:
    title: str
    description: str
    price: float


@dataclass(slots=True)
class FeatureImpact:
    feature_name: str
    shap_value: float
    feature_value: str = ""
    display_name: str = ""


@dataclass(slots=True)
class PricingLLMInput:
    target_title: str
    target_description: str = ""
    category_hint: str = ""
    brand_hint: str = ""
    currency: str = "UAH"
    model_price: float = 0.0
    comparables: list[Comparable] = field(default_factory=list)
    feature_impacts: list[FeatureImpact] = field(default_factory=list)


@dataclass(slots=True)
class FeatureReason:
    attribute_label: str
    attribute_value: str
    impact: str
    explanation_uk: str


@dataclass(slots=True)
class PricingLLMOutput:
    final_price: float
    confidence: str
    summary_uk: str
    detailed_explanation_uk: str
    feature_reasons: list[FeatureReason] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PricingLLMOutput:
        try:
            final_price = float(payload["final_price"])
            if not (math.isfinite(final_price) and final_price > 0):
                raise ValueError("final_price must be a positive number")
            return cls(
                final_price=final_price,
                confidence=str(payload["confidence"]),
                summary_uk=str(payload["summary_uk"]),
                detailed_explanation_uk=str(payload["detailed_explanation_uk"]),
                feature_reasons=[FeatureReason(**item) for item in payload["feature_reasons"]],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"The LLM answer does not follow the schema: {exc!r}") from exc
