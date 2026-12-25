"""Inputs and outputs of the price model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelFeatureInput:
    item_id: str = ""
    bm25_feature_names: list[str] = field(default_factory=list)
    bm25_feature_values: list[float] = field(default_factory=list)
    extracted_features: dict[str, Any] = field(default_factory=dict)
    feature_display_names: dict[str, str] = field(default_factory=dict)
    query_text_embedding: list[float] = field(default_factory=list)
    query_image_embedding: list[float] = field(default_factory=list)
    neighbor_text_embedding: list[float] = field(default_factory=list)
    neighbor_image_embedding: list[float] = field(default_factory=list)
    neighbor_price_features: dict[str, float] = field(default_factory=dict)
    context_features: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.bm25_feature_names) != len(self.bm25_feature_values):
            raise ValueError(
                "bm25_feature_names and bm25_feature_values must have the same length."
            )


@dataclass(slots=True)
class PricingTrainingExample:
    features: ModelFeatureInput
    target_price: float


@dataclass(slots=True)
class ShapValue:
    feature_name: str
    feature_value: str
    shap_value: float
    display_name: str


@dataclass(slots=True)
class PredictionConfidence:
    score: float
    label: str
    expected_abs_error: float
    interval_low: float
    interval_high: float
    explanation: str


@dataclass(slots=True)
class ModelPrediction:
    item_id: str
    predicted_price: float
    confidence: PredictionConfidence
    shap_values: list[ShapValue] = field(default_factory=list)
