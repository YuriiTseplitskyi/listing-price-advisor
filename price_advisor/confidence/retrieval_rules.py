"""Rules on the comparables: enough of them, and prices that agree."""

from __future__ import annotations

from .adaptive import (
    allowed_price_range_ratio,
    baseline_category_range_ratio,
    choose_adaptive_window_months,
    count_products_in_window,
    filter_products_in_window,
    observed_full_range_ratio,
    required_similar_product_count,
)
from .contracts import RetrievalConfidenceInput, RetrievalConfidenceResult, RuleCheckResult


def evaluate_retrieval_confidence(
    input_data: RetrievalConfidenceInput,
) -> RetrievalConfidenceResult:
    popularity_count_6m = count_products_in_window(
        reference_date=input_data.query_created_at,
        products=input_data.similar_products,
        window_months=input_data.maximum_window_months,
    )
    adaptive_window_months = choose_adaptive_window_months(
        popularity_count_6m=popularity_count_6m,
        minimum_window_months=input_data.minimum_window_months,
        maximum_window_months=input_data.maximum_window_months,
        popularity_reference_6m=(
            None
            if input_data.category_price_profile is None
            else input_data.category_price_profile.popularity_reference_6m
        ),
    )
    filtered_products = filter_products_in_window(
        reference_date=input_data.query_created_at,
        products=input_data.similar_products,
        window_months=adaptive_window_months,
    )
    required_count = required_similar_product_count(popularity_count_6m)
    actual_count = len(filtered_products)
    enough_products_passed = actual_count >= required_count
    enough_products_rule = RuleCheckResult(
        rule_key="retrieval.enough_similar_products",
        passed=enough_products_passed,
        actual_value=float(actual_count),
        threshold_value=float(required_count),
        explanation=(
            f"Found {actual_count} similar products in the adaptive "
            f"{adaptive_window_months}-month window; "
            f"required at least {required_count} for this popularity level."
        ),
        details={
            "adaptive_window_months": adaptive_window_months,
            "popularity_count_6m": popularity_count_6m,
        },
    )

    window_prices = [item.price for item in filtered_products]
    actual_range_ratio = observed_full_range_ratio(window_prices)
    baseline_ratio = baseline_category_range_ratio(
        category_price_profile=input_data.category_price_profile,
        prices_from_products=[item.price for item in input_data.similar_products],
    )
    allowed_ratio = allowed_price_range_ratio(
        baseline_ratio=baseline_ratio,
        window_months=adaptive_window_months,
        popularity_count_6m=popularity_count_6m,
    )
    range_passed = actual_range_ratio <= allowed_ratio
    range_rule = RuleCheckResult(
        rule_key="retrieval.price_range_not_too_wide",
        passed=range_passed,
        actual_value=round(actual_range_ratio, 4),
        threshold_value=round(allowed_ratio, 4),
        explanation=(
            f"Observed min/max price range ratio is {actual_range_ratio:.2f}; "
            f"allowed ratio for this category/popularity context is {allowed_ratio:.2f}."
        ),
        details={
            "baseline_category_range_ratio": round(baseline_ratio, 4),
            "min_price": min(window_prices) if window_prices else 0.0,
            "max_price": max(window_prices) if window_prices else 0.0,
        },
    )

    return RetrievalConfidenceResult(
        passed=enough_products_rule.passed and range_rule.passed,
        adaptive_window_months=adaptive_window_months,
        popularity_count_6m=popularity_count_6m,
        required_similar_count=required_count,
        similar_count_within_window=actual_count,
        enough_similar_products_rule=enough_products_rule,
        price_range_rule=range_rule,
    )
