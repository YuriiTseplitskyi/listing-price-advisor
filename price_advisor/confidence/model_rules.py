"""Rules on the prediction: a confident model that agrees with the comparables."""

from __future__ import annotations

from .adaptive import (
    allowed_prediction_gap_ratio,
    allowed_price_range_ratio,
    baseline_category_range_ratio,
    count_products_in_window,
    filter_products_in_window,
    median_price,
)
from .contracts import ModelConfidenceInput, ModelConfidenceResult, RuleCheckResult


def evaluate_model_confidence(input_data: ModelConfidenceInput) -> ModelConfidenceResult:
    model_score = float(input_data.model_confidence_score)
    model_threshold = float(input_data.model_confidence_threshold)
    model_passed = model_score >= model_threshold
    model_rule = RuleCheckResult(
        rule_key="model.confidence_threshold",
        passed=model_passed,
        actual_value=round(model_score, 4),
        threshold_value=round(model_threshold, 4),
        explanation=(
            f"LightGBM confidence score is {model_score:.2f}; "
            f"required at least {model_threshold:.2f}."
        ),
    )

    window_months = input_data.selected_window_months
    popularity_count_6m = count_products_in_window(
        reference_date=input_data.query_created_at,
        products=input_data.similar_products,
        window_months=6,
    )
    selected_products = filter_products_in_window(
        reference_date=input_data.query_created_at,
        products=input_data.similar_products,
        window_months=window_months,
    )

    median_similar_price = median_price(selected_products)
    baseline_ratio = baseline_category_range_ratio(
        category_price_profile=input_data.category_price_profile,
        prices_from_products=[item.price for item in selected_products],
    )
    allowed_range_ratio_value = allowed_price_range_ratio(
        baseline_ratio=baseline_ratio,
        window_months=window_months,
        popularity_count_6m=popularity_count_6m,
    )
    allowed_gap_ratio_value = allowed_prediction_gap_ratio(
        allowed_range_ratio_value=allowed_range_ratio_value,
        popularity_count_6m=popularity_count_6m,
    )

    if median_similar_price <= 0:
        observed_gap_ratio = 1.0
    else:
        observed_gap_ratio = (
            abs(input_data.predicted_price - median_similar_price) / median_similar_price
        )
    gap_passed = median_similar_price > 0 and observed_gap_ratio <= allowed_gap_ratio_value
    prediction_vs_median_rule = RuleCheckResult(
        rule_key="model.prediction_not_too_far_from_similar_median",
        passed=gap_passed,
        actual_value=round(observed_gap_ratio, 4),
        threshold_value=round(allowed_gap_ratio_value, 4),
        explanation=(
            f"Prediction/median gap ratio is {observed_gap_ratio:.2f}; "
            f"allowed gap ratio is {allowed_gap_ratio_value:.2f}."
        ),
        details={
            "median_similar_price": round(median_similar_price, 2),
            "selected_window_months": window_months,
            "selected_similar_count": len(selected_products),
        },
    )

    return ModelConfidenceResult(
        passed=model_rule.passed and prediction_vs_median_rule.passed,
        median_similar_price=round(median_similar_price, 2),
        allowed_prediction_gap_ratio=round(allowed_gap_ratio_value, 4),
        observed_prediction_gap_ratio=round(observed_gap_ratio, 4),
        model_confidence_rule=model_rule,
        prediction_vs_median_rule=prediction_vs_median_rule,
    )
