"""Repricing rules: one signal, one direction and a price taken from the market."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schemas import (
    DiagnosticReason,
    MarketState,
    MarketTemperature,
    PriceTrend,
    RepricingDiagnostic,
    RepricingDirection,
    RepricingSignal,
    SellerMarketPosition,
)
from .severity import assess_signal


@dataclass(frozen=True, slots=True)
class RepricingConfig:
    overpriced_ratio: float = 1.08
    stale_age_ratio: float = 1.35
    severe_stale_age_ratio: float = 2.0
    stale_max_age_days: float = 14.0
    light_inventory_pressure: float = 0.75
    elevated_inventory_pressure: float = 1.25


@dataclass(slots=True)
class Candidate:
    signal: RepricingSignal
    direction: RepricingDirection
    strength: float
    reasons: list[DiagnosticReason]
    suggested_price: float | None = None


def _reason(code: str, message: str, **context: Any) -> DiagnosticReason:
    return DiagnosticReason(code=code, message=message, context=context)


class RepricingAdvisor:
    """The rules are checked in order: rising market, stale listing, otherwise keep."""

    def __init__(self, config: RepricingConfig | None = None) -> None:
        self.config = config or RepricingConfig()

    def evaluate(self, state: MarketState) -> RepricingDiagnostic:
        candidate = (
            self._rising_market(state) or self._stale_listing(state) or self._well_positioned(state)
        )
        assessment = assess_signal(candidate.strength, self._evidence_points(state))
        delta = None
        if candidate.suggested_price is not None and state.current_price is not None:
            delta = round(candidate.suggested_price - state.current_price, 2)
        return RepricingDiagnostic(
            listing_id=state.listing_id,
            primary_signal=candidate.signal,
            direction_hint=candidate.direction,
            severity=assessment.severity,
            confidence=assessment.confidence,
            suggested_price=candidate.suggested_price,
            suggested_price_delta=delta,
            reasoning=candidate.reasons,
            market_state=state,
        )

    def _rising_market(self, state: MarketState) -> Candidate | None:
        """Raise when recent sales went up and the listing is not above the market yet."""
        if state.price_trend != PriceTrend.INCREASING or self._is_above_market(state):
            return None

        strength = 0.7
        reasons = [_reason("recent_prices_rising", "recent sale prices of similar items went up")]
        if (
            state.inventory_pressure is not None
            and state.inventory_pressure <= self.config.light_inventory_pressure
        ):
            strength += 0.1
            reasons.append(
                _reason(
                    "inventory_pressure_light",
                    "few similar active listings compete",
                    inventory_pressure=state.inventory_pressure,
                )
            )
        if state.seller_market_position == SellerMarketPosition.BELOW_MARKET:
            reasons.append(
                _reason("seller_position_below_market", "the price is below the usual sale prices")
            )
        if state.market_label == MarketTemperature.HOT:
            strength += 0.05
            reasons.append(_reason("market_label_hot", "similar items sell actively"))
        return Candidate(
            signal=RepricingSignal.UNDERPRICED_OPPORTUNITY,
            direction=RepricingDirection.CONSIDER_RAISING,
            strength=strength,
            reasons=reasons,
            suggested_price=self._raised_price(state),
        )

    def _stale_listing(self, state: MarketState) -> Candidate | None:
        """Lower when the listing is older than similar items usually need, or than two weeks."""
        config = self.config
        age_ratio, age_days = state.listing_age_ratio, state.listing_age_days
        stale_by_ratio = age_ratio is not None and age_ratio >= config.stale_age_ratio
        stale_by_age = age_days is not None and age_days >= config.stale_max_age_days
        if not stale_by_ratio and not stale_by_age:
            return None

        strength = 0.7
        reasons = []
        if stale_by_ratio:
            if age_ratio >= config.severe_stale_age_ratio:
                strength = 0.85
            reasons.append(
                _reason(
                    "listing_age_above_market_norm",
                    "the listing is active longer than similar items usually need to sell",
                    listing_age_ratio=age_ratio,
                    median_time_to_sale_days=state.median_time_to_sale_days,
                )
            )
        if stale_by_age:
            strength = max(strength, 0.75)
            reasons.append(
                _reason(
                    "listing_active_more_than_two_weeks",
                    "the listing is active for more than two weeks",
                    listing_age_days=age_days,
                )
            )
        if (
            state.inventory_pressure is not None
            and state.inventory_pressure >= config.elevated_inventory_pressure
        ):
            strength += 0.05
            reasons.append(
                _reason(
                    "inventory_pressure_elevated",
                    "many similar active listings compete",
                    inventory_pressure=state.inventory_pressure,
                )
            )
        if state.price_trend == PriceTrend.DECREASING:
            strength += 0.05
            reasons.append(_reason("sold_prices_softening", "recent sale prices went down"))
        return Candidate(
            signal=RepricingSignal.STALE_LISTING,
            direction=RepricingDirection.CONSIDER_LOWERING,
            strength=strength,
            reasons=reasons,
            suggested_price=self._lowered_price(state),
        )

    def _well_positioned(self, state: MarketState) -> Candidate:
        reasons = [_reason("no_explicit_repricing_trigger", "no rule asks for a price change")]
        if state.seller_market_position == SellerMarketPosition.IN_MARKET:
            reasons.append(
                _reason(
                    "price_within_market_band",
                    "the price is inside the usual range",
                    p25_sold_price=state.p25_sold_price,
                    p75_sold_price=state.p75_sold_price,
                )
            )
        return Candidate(
            signal=RepricingSignal.WELL_POSITIONED,
            direction=RepricingDirection.KEEP,
            strength=0.35,
            reasons=reasons,
        )

    def _is_above_market(self, state: MarketState) -> bool:
        if state.seller_market_position == SellerMarketPosition.ABOVE_MARKET:
            return True
        if state.current_price is None or not state.median_sold_price:
            return False
        return state.current_price / state.median_sold_price >= self.config.overpriced_ratio

    @staticmethod
    def _raised_price(state: MarketState) -> float | None:
        """The smallest market anchor above the current price."""
        if state.current_price is None:
            return None
        anchors = [
            state.trend_recent_median_sold_price,
            state.median_sold_price,
            state.p75_sold_price,
        ]
        if state.trend_average_price_delta is not None:
            anchors.append(state.current_price + state.trend_average_price_delta)
        higher = [value for value in anchors if value is not None and value > state.current_price]
        return round(min(higher), 2) if higher else None

    @staticmethod
    def _lowered_price(state: MarketState) -> float | None:
        """The largest market anchor below the current price."""
        if state.current_price is None:
            return None
        anchors = [state.median_sold_price, state.median_active_price, state.p25_sold_price]
        if state.trend_average_price_delta is not None:
            anchors.append(state.current_price + state.trend_average_price_delta)
        lower = [
            value for value in anchors if value is not None and 0 < value < state.current_price
        ]
        return round(max(lower), 2) if lower else None

    @staticmethod
    def _evidence_points(state: MarketState) -> int:
        return sum(
            [
                state.current_price is not None,
                state.median_sold_price is not None or state.median_active_price is not None,
                state.listing_age_ratio is not None,
                state.listing_age_days is not None,
                state.inventory_pressure is not None,
                state.price_trend is not None,
                state.market_label != MarketTemperature.UNKNOWN,
                state.seller_market_position != SellerMarketPosition.UNKNOWN,
            ]
        )
