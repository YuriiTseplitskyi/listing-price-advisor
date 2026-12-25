import numpy as np
import pytest

from price_advisor.model import (
    LightGBMModelConfig,
    LightGBMPriceModel,
    ModelFeatureInput,
    PricingTrainingExample,
)
from price_advisor.model.features import describe_feature


def example(storage, noise=0.0):
    features = ModelFeatureInput(
        item_id=f"phone-{storage}",
        extracted_features={"storage_gb": storage},
        feature_display_names={"storage_gb": "Storage"},
        neighbor_price_features={"neighbor_price_weighted_mean": 1000.0},
        context_features={"category": "phones" if storage > 100 else "books"},
    )
    return PricingTrainingExample(features, 1000 + 10 * storage + noise)


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    rows = [example(int(size), rng.normal(0, 20)) for size in rng.choice([64, 128, 256], 300)]
    config = LightGBMModelConfig(n_estimators=80)
    return LightGBMPriceModel(config).fit(rows[:240], validation_examples=rows[240:])


def test_learns_the_price_and_names_the_feature(model):
    cheap, expensive = model.predict([example(64).features, example(256).features])
    assert cheap.predicted_price == pytest.approx(1640, rel=0.03)
    assert expensive.predicted_price == pytest.approx(3560, rel=0.03)
    assert expensive.confidence.interval_low < 3560 < expensive.confidence.interval_high
    top = expensive.shap_values[0]
    assert (top.display_name, top.feature_value) == ("Storage", "256")
    assert top.shap_value > 0


def test_unseen_category_and_missing_features_still_get_a_price(model):
    unknown = ModelFeatureInput(context_features={"category": "boats"})
    assert model.predict([unknown])[0].predicted_price > 0


def test_one_hot_columns_of_other_categories_are_not_shown():
    item = example(256).features
    assert describe_feature(item, "context::category=books") is None
    assert describe_feature(item, "context::category=phones") == ("category", "phones", "Category")


def test_model_must_be_fitted_first():
    with pytest.raises(RuntimeError, match="not fit"):
        LightGBMPriceModel().predict([example(64).features])
    with pytest.raises(ValueError, match="must not be empty"):
        LightGBMPriceModel().fit([])
