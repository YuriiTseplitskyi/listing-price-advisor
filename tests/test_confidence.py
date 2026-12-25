from datetime import timedelta

import pytest
from conftest import NOW

from price_advisor.confidence import (
    CategoryPriceProfile,
    ModelConfidenceInput,
    RetrievalConfidenceInput,
    SimilarProductEvidence,
    evaluate_model_confidence,
    evaluate_retrieval_confidence,
)
from price_advisor.confidence.adaptive import (
    choose_adaptive_window_months,
    required_similar_product_count,
)


def evidence(prices, days_ago=5):
    return [
        SimilarProductEvidence(f"item-{number}", price, NOW - timedelta(days=days_ago))
        for number, price in enumerate(prices)
    ]


def retrieval(products, **options):
    return evaluate_retrieval_confidence(
        RetrievalConfidenceInput(query_created_at=NOW, similar_products=products, **options)
    )


@pytest.mark.parametrize(
    ("popularity", "window", "required"), [(2, 6, 3), (5, 5, 4), (12, 4, 5), (40, 1, 10)]
)
def test_popular_products_need_more_and_fresher_evidence(popularity, window, required):
    assert choose_adaptive_window_months(popularity_count_6m=popularity) == window
    assert required_similar_product_count(popularity) == required


def test_consistent_prices_pass():
    assert retrieval(evidence([100, 105, 110, 98, 102])).passed


def test_too_few_products_fail():
    result = retrieval(evidence([100, 101]))
    assert not result.passed
    assert not result.enough_similar_products_rule.passed
    assert result.price_range_rule.passed


def test_wide_prices_fail():
    result = retrieval(evidence([100, 110, 120, 130, 5000]))
    assert result.enough_similar_products_rule.passed
    assert not result.price_range_rule.passed


def test_old_and_future_products_do_not_count():
    products = evidence([100] * 5, days_ago=400) + evidence([100] * 5, days_ago=-3)
    assert retrieval(products).similar_count_within_window == 0


def test_category_with_wide_prices_allows_a_wider_range():
    products = evidence([100, 150, 200, 250, 320])
    narrow = CategoryPriceProfile(typical_range_ratio=1.1)
    wide = CategoryPriceProfile(typical_range_ratio=4.0)
    assert not retrieval(products, category_price_profile=narrow).passed
    assert retrieval(products, category_price_profile=wide).passed


@pytest.mark.parametrize(
    ("price", "score", "passed"), [(102, 0.8, True), (102, 0.3, False), (400, 0.8, False)]
)
def test_prediction_must_be_confident_and_close_to_the_median(price, score, passed):
    result = evaluate_model_confidence(
        ModelConfidenceInput(
            predicted_price=price,
            model_confidence_score=score,
            query_created_at=NOW,
            selected_window_months=1,
            similar_products=evidence([100, 105, 110, 98, 102]),
        )
    )
    assert result.median_similar_price == 102
    assert result.passed is passed
