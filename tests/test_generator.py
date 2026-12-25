import numpy as np
import pytest

from price_advisor.demo.samples import GENERATOR_SAMPLES
from price_advisor.generator import PriceGenerator, PricingRequest, build_training_examples
from price_advisor.generator.listing_features import extract_listing_features
from price_advisor.generator.pipeline import bootstrap_text_embedding
from price_advisor.llm import LLMError, PricingLLMOutput

PHONE, CURIO = (
    {"title": sample["title"], "description": sample["description"]} for sample in GENERATOR_SAMPLES
)


class FakeReasoner:
    def __init__(self, error=None):
        self.error = error
        self.request = None

    def analyze(self, request):
        self.request = request
        if self.error:
            raise self.error
        return PricingLLMOutput(12345, "high", "Коротко", "Докладно")


def with_reasoner(demo, reasoner):
    base = demo.generator
    return PriceGenerator(base.catalogue, base.model, reasoner=reasoner, clock=base.clock)


def test_free_text_gets_a_price_near_the_comparables(demo):
    result = demo.generator.run(PricingRequest(**PHONE))
    assert result.stop_stage == ""
    assert result.category == "smartphones"
    prices = [item.price for item in result.comparables]
    assert min(prices) < result.price < max(prices)
    assert result.llm_mode == "dry_run"
    assert "LLM is off" in result.warnings[0]


def test_scattered_prices_are_refused_with_a_reason(demo):
    result = demo.generator.run(PricingRequest(**CURIO))
    assert result.price is None
    assert result.model_prediction is None
    assert result.stop_stage == "retrieval"
    failed = [rule["rule_key"] for rule in result.decision_explanation.failed_rules]
    assert failed == ["retrieval.price_range_not_too_wide"]
    assert "Розкид цін" in result.decision_explanation.detailed_explanation_uk


def test_a_refusal_can_be_overridden(demo):
    result = demo.generator.run(PricingRequest(**CURIO, force_predict=True))
    assert result.scenario == "forced"
    assert result.price > 0
    assert any("forced" in warning for warning in result.warnings)


def test_an_unsure_model_is_refused(demo):
    result = demo.generator.run(PricingRequest(**PHONE, model_confidence_threshold=0.99))
    assert result.stop_stage == "model"
    assert result.price is None
    assert "Впевненість моделі" in result.decision_explanation.detailed_explanation_uk


def test_listing_id_uses_its_own_text_and_skips_itself(demo):
    listing = next(
        item for item in demo.generator.catalogue.listings[-200:] if item.category == "sneakers"
    )
    result = demo.generator.run(PricingRequest(listing_id=listing.listing_id))
    assert result.title == listing.title
    assert listing.listing_id not in {item.listing_id for item in result.comparables}


def test_bad_requests(demo):
    with pytest.raises(ValueError, match="title or a listing id"):
        demo.generator.run(PricingRequest(title="  "))
    with pytest.raises(LookupError, match="not found"):
        demo.generator.run(PricingRequest(listing_id="missing"))
    with pytest.raises(ValueError, match="shares a word"):
        demo.generator.run(PricingRequest(title="qwertyuiop"))


def test_llm_sets_the_final_price(demo):
    reasoner = FakeReasoner()
    result = with_reasoner(demo, reasoner).run(PricingRequest(**PHONE))
    assert (result.price, result.llm_mode, result.warnings) == (12345, "live", [])
    assert reasoner.request.model_price == result.model_prediction.predicted_price
    assert len(reasoner.request.comparables) == 10


def test_llm_failure_keeps_the_model_price(demo):
    reasoner = FakeReasoner(LLMError("HTTP 500"))
    result = with_reasoner(demo, reasoner).run(PricingRequest(**PHONE))
    assert result.llm_mode == "failed"
    assert result.price == result.model_prediction.predicted_price
    assert "HTTP 500" in result.warnings[0]


def test_llm_is_not_called_for_a_refusal(demo):
    reasoner = FakeReasoner()
    with_reasoner(demo, reasoner).run(PricingRequest(**CURIO))
    assert reasoner.request is None


def test_query_vector_comes_from_listings_with_the_same_words(make_catalogue, make_listing):
    catalogue = make_catalogue(
        [make_listing("lamp", title="лампа"), make_listing("chair", title="крісло")],
        [[1, 0], [0, 1]],
    )
    np.testing.assert_allclose(bootstrap_text_embedding(catalogue, "крісло", ""), [0, 1])


def test_training_neighbours_exclude_the_listing_itself(make_catalogue, make_listing):
    listings = [make_listing("a", 100), make_listing("b", 700)]
    vectors = np.ones((2, 2), dtype=np.float32)
    examples = build_training_examples(make_catalogue(listings, vectors), listings, vectors)
    medians = [row.features.neighbor_price_features["neighbor_price_median"] for row in examples]
    assert medians == [700, 100]


def test_listing_features():
    features, _ = extract_listing_features(
        title="Телефон 256 ГБ", description="Стан як новий, батарея 91%, коробка, зарядка"
    )
    assert features["storage_gb"] == 256
    assert features["battery_percent"] == 91
    assert features["box_included"] == features["charger_included"] == 1
    assert features["condition_like_new"] == 1
