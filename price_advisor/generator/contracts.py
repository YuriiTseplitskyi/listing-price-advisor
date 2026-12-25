"""Request and result of the price generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from price_advisor.confidence import ModelConfidenceResult, RetrievalConfidenceResult
from price_advisor.llm import PricingLLMOutput
from price_advisor.model import ModelPrediction
from price_advisor.retrieval import NeighborPriceSummary


@dataclass(slots=True)
class PricingRequest:
    """Either free text (a title) or the id of a listing in the catalogue."""

    title: str = ""
    description: str = ""
    listing_id: str = ""
    category: str = ""
    currency: str = "UAH"
    top_k: int = 12
    force_predict: bool = False
    model_confidence_threshold: float = 0.55


@dataclass(slots=True)
class DecisionExplanation:
    summary_uk: str
    detailed_explanation_uk: str
    next_steps_uk: list[str] = field(default_factory=list)
    failed_rules: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ComparableListing:
    listing_id: str
    title: str
    description: str
    price: float
    status: str
    similarity: float
    distance: float


@dataclass(slots=True)
class PricingResult:
    """`stop_stage` is empty when a price is shown, otherwise it names the gate that refused."""

    title: str
    category: str
    currency: str
    scenario: str
    stop_stage: str
    retrieval_space: str
    comparables: list[ComparableListing]
    price_summary: NeighborPriceSummary
    retrieval_confidence: RetrievalConfidenceResult
    model_prediction: ModelPrediction | None = None
    model_confidence: ModelConfidenceResult | None = None
    decision_explanation: DecisionExplanation | None = None
    llm_mode: str = "not_reached"
    llm_output: PricingLLMOutput | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def price(self) -> float | None:
        """The price shown to the seller, or None when a gate refused."""
        if self.stop_stage or self.model_prediction is None:
            return None
        if self.llm_output is not None:
            return self.llm_output.final_price
        return self.model_prediction.predicted_price
