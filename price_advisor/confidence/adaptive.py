"""Thresholds that adapt to how many similar products the market offers."""

from __future__ import annotations

from datetime import datetime
from statistics import median

from .contracts import CategoryPriceProfile, SimilarProductEvidence


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def months_ago(reference_date: datetime, candidate_date: datetime) -> float:
    delta_days = (reference_date - candidate_date).total_seconds() / 86400.0
    return max(delta_days, 0.0) / 30.4375


def filter_products_in_window(
    *,
    reference_date: datetime,
    products: list[SimilarProductEvidence],
    window_months: int,
) -> list[SimilarProductEvidence]:
    if window_months <= 0:
        return []
    filtered = [
        item
        for item in products
        if item.dated_at <= reference_date
        and months_ago(reference_date, item.dated_at) <= window_months
    ]
    return sorted(filtered, key=lambda item: item.dated_at, reverse=True)


def count_products_in_window(
    *,
    reference_date: datetime,
    products: list[SimilarProductEvidence],
    window_months: int,
) -> int:
    return len(
        filter_products_in_window(
            reference_date=reference_date, products=products, window_months=window_months
        )
    )


def choose_adaptive_window_months(
    *,
    popularity_count_6m: int,
    minimum_window_months: int = 1,
    maximum_window_months: int = 6,
    popularity_reference_6m: int | None = None,
) -> int:
    popularity_signal = max(popularity_count_6m, popularity_reference_6m or 0)
    if popularity_signal >= 40:
        chosen = 1
    elif popularity_signal >= 25:
        chosen = 2
    elif popularity_signal >= 15:
        chosen = 3
    elif popularity_signal >= 8:
        chosen = 4
    elif popularity_signal >= 5:
        chosen = 5
    else:
        chosen = 6
    return int(clamp(float(chosen), float(minimum_window_months), float(maximum_window_months)))


def required_similar_product_count(popularity_count_6m: int) -> int:
    if popularity_count_6m >= 40:
        return 10
    if popularity_count_6m >= 25:
        return 8
    if popularity_count_6m >= 15:
        return 6
    if popularity_count_6m >= 8:
        return 5
    if popularity_count_6m >= 5:
        return 4
    return 3


def robust_range_ratio(prices: list[float]) -> float:
    if not prices:
        return 1.0
    ordered = sorted(float(price) for price in prices if price > 0)
    if not ordered:
        return 1.0
    if len(ordered) == 1:
        return 1.0
    q1_index = int((len(ordered) - 1) * 0.25)
    q3_index = int((len(ordered) - 1) * 0.75)
    p25 = max(ordered[q1_index], 1.0)
    p75 = max(ordered[q3_index], p25)
    return max(1.0, p75 / p25)


def baseline_category_range_ratio(
    *,
    category_price_profile: CategoryPriceProfile | None,
    prices_from_products: list[float],
) -> float:
    if category_price_profile is not None:
        if (
            category_price_profile.typical_range_ratio is not None
            and category_price_profile.typical_range_ratio > 0
        ):
            return category_price_profile.typical_range_ratio
        if (
            category_price_profile.p25_price > 0
            and category_price_profile.p75_price >= category_price_profile.p25_price
        ):
            return max(1.0, category_price_profile.p75_price / category_price_profile.p25_price)
    observed = robust_range_ratio(prices_from_products)
    if observed > 1.0:
        return observed
    return 1.8


def allowed_price_range_ratio(
    *,
    baseline_ratio: float,
    window_months: int,
    popularity_count_6m: int,
) -> float:
    scarcity_multiplier = 1.0 + 0.35 * (1.0 - min(popularity_count_6m / 40.0, 1.0))
    window_multiplier = 1.0 + 0.10 * max(window_months - 1, 0)
    return clamp(baseline_ratio * scarcity_multiplier * window_multiplier, 1.5, 6.5)


def observed_full_range_ratio(prices: list[float]) -> float:
    positive_prices = [float(price) for price in prices if float(price) > 0]
    if not positive_prices:
        return 1.0
    return max(positive_prices) / max(min(positive_prices), 1.0)


def allowed_prediction_gap_ratio(
    *,
    allowed_range_ratio_value: float,
    popularity_count_6m: int,
) -> float:
    base_gap = 0.18 + 0.22 * (allowed_range_ratio_value - 1.0)
    scarcity_bonus = 0.10 * (1.0 - min(popularity_count_6m / 40.0, 1.0))
    return clamp(base_gap + scarcity_bonus, 0.18, 0.75)


def median_price(products: list[SimilarProductEvidence]) -> float:
    prices = [item.price for item in products if item.price > 0]
    if not prices:
        return 0.0
    return float(median(prices))
