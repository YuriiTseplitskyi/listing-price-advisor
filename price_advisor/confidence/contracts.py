"""Inputs and outputs of the confidence rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class SimilarProductEvidence:
    listing_id: str
    price: float
    dated_at: datetime
    similarity: float = 0.0


@dataclass(slots=True)
class CategoryPriceProfile:
    category: str = ""
    median_price: float = 0.0
    p25_price: float = 0.0
    p75_price: float = 0.0
    typical_range_ratio: float | None = None
    popularity_reference_6m: int | None = None


@dataclass(slots=True)
class RetrievalConfidenceInput:
    query_created_at: datetime
    similar_products: list[SimilarProductEvidence] = field(default_factory=list)
    category_price_profile: CategoryPriceProfile | None = None
    minimum_window_months: int = 1
    maximum_window_months: int = 6


@dataclass(slots=True)
class ModelConfidenceInput:
    predicted_price: float
    model_confidence_score: float
    query_created_at: datetime
    selected_window_months: int
    model_confidence_threshold: float = 0.55
    similar_products: list[SimilarProductEvidence] = field(default_factory=list)
    category_price_profile: CategoryPriceProfile | None = None


@dataclass(slots=True)
class RuleCheckResult:
    rule_key: str
    passed: bool
    actual_value: float
    threshold_value: float
    explanation: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalConfidenceResult:
    passed: bool
    adaptive_window_months: int
    popularity_count_6m: int
    required_similar_count: int
    similar_count_within_window: int
    enough_similar_products_rule: RuleCheckResult
    price_range_rule: RuleCheckResult


@dataclass(slots=True)
class ModelConfidenceResult:
    passed: bool
    median_similar_price: float
    allowed_prediction_gap_ratio: float
    observed_prediction_gap_ratio: float
    model_confidence_rule: RuleCheckResult
    prediction_vs_median_rule: RuleCheckResult
