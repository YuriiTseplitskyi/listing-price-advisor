"""Shared types of the advisor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PriceTrend(StrEnum):
    INCREASING = "increasing"
    STABLE = "stable"
    DECREASING = "decreasing"


class MarketTemperature(StrEnum):
    HOT = "hot"
    NORMAL = "normal"
    COLD = "cold"
    UNKNOWN = "unknown"


class SellerMarketPosition(StrEnum):
    BELOW_MARKET = "below_market"
    IN_MARKET = "in_market"
    ABOVE_MARKET = "above_market"
    UNKNOWN = "unknown"


class RepricingSignal(StrEnum):
    UNDERPRICED_OPPORTUNITY = "underpriced_opportunity"
    STALE_LISTING = "stale_listing"
    WELL_POSITIONED = "well_positioned"


class RepricingDirection(StrEnum):
    KEEP = "keep"
    CONSIDER_LOWERING = "consider_lowering"
    CONSIDER_RAISING = "consider_raising"


class AdviceSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(slots=True)
class MarketState:
    """What the market around one active listing looks like."""

    listing_id: str
    category: str = ""
    current_price: float | None = None
    listing_age_days: float | None = None
    market_label: MarketTemperature = MarketTemperature.UNKNOWN
    seller_market_position: SellerMarketPosition = SellerMarketPosition.UNKNOWN
    similar_sold_count: int = 0
    similar_active_count: int = 0
    median_sold_price: float | None = None
    p25_sold_price: float | None = None
    p75_sold_price: float | None = None
    median_active_price: float | None = None
    median_time_to_sale_days: float | None = None
    inventory_pressure: float | None = None
    listing_age_ratio: float | None = None
    price_trend: PriceTrend | None = None
    trend_recent_window_days: int = 7
    trend_older_median_sold_price: float | None = None
    trend_recent_median_sold_price: float | None = None
    trend_average_price_delta: float | None = None


@dataclass(slots=True)
class DiagnosticReason:
    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RepricingDiagnostic:
    listing_id: str
    primary_signal: RepricingSignal
    direction_hint: RepricingDirection
    severity: AdviceSeverity
    confidence: float
    suggested_price: float | None
    suggested_price_delta: float | None
    reasoning: list[DiagnosticReason]
    market_state: MarketState


@dataclass(slots=True)
class RepricingExplanation:
    headline: str
    summary: str
    reasons: list[str]
