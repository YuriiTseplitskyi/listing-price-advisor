import pytest
from conftest import NOW

from price_advisor.advisor import MarketState, PricingAdvisor, RepricingAdvisor
from price_advisor.advisor.explanation import build_explanation
from price_advisor.advisor.market import build_listing_cohorts, build_market_state
from price_advisor.advisor.schemas import PriceTrend, SellerMarketPosition


def state(**fields):
    defaults = {
        "listing_id": "x",
        "current_price": 100.0,
        "listing_age_days": 2.0,
        "listing_age_ratio": 0.5,
        "median_sold_price": 100.0,
        "p25_sold_price": 90.0,
        "p75_sold_price": 110.0,
        "price_trend": PriceTrend.STABLE,
        "seller_market_position": SellerMarketPosition.IN_MARKET,
    }
    return MarketState(**(defaults | fields))


def test_fair_fresh_listing_is_kept():
    result = RepricingAdvisor().evaluate(state())
    assert result.direction_hint == "keep"
    assert result.suggested_price is None


def test_rising_prices_suggest_the_nearest_higher_anchor():
    result = RepricingAdvisor().evaluate(
        state(
            price_trend=PriceTrend.INCREASING,
            trend_recent_median_sold_price=125.0,
            trend_average_price_delta=20.0,
        )
    )
    assert result.direction_hint == "consider_raising"
    assert result.suggested_price == 110
    assert result.suggested_price_delta == 10


def test_a_price_above_the_market_is_not_raised():
    result = RepricingAdvisor().evaluate(
        state(current_price=120.0, price_trend=PriceTrend.INCREASING)
    )
    assert result.direction_hint == "keep"


def test_stale_listing_suggests_the_nearest_lower_anchor():
    result = RepricingAdvisor().evaluate(
        state(current_price=130.0, listing_age_days=20.0, listing_age_ratio=4.0)
    )
    assert result.direction_hint == "consider_lowering"
    assert result.suggested_price == 100
    assert result.severity == "high"
    assert "20 днів" in build_explanation(result).summary


def test_stale_listing_that_is_already_cheap_gets_no_price():
    result = RepricingAdvisor().evaluate(state(current_price=50.0, listing_age_days=30.0))
    assert result.direction_hint == "consider_lowering"
    assert result.suggested_price is None
    assert build_explanation(result).summary


def test_market_state_from_the_catalogue(make_catalogue, make_listing):
    listings = [
        make_listing("target", 100, status="ACTIVE", days_ago=6),
        make_listing("old-1", 100, days_ago=33),
        make_listing("old-2", 110, days_ago=33),
        make_listing("new-1", 140, days_ago=4),
        make_listing("new-2", 150, days_ago=4),
        make_listing("rival", 120, status="ACTIVE"),
        make_listing("withdrawn", 9000, status="DELETED"),
        make_listing("other", 9000, category="boats"),
    ]
    catalogue = make_catalogue(listings)
    result = build_market_state(build_listing_cohorts(catalogue, "target"), NOW)
    assert (result.similar_sold_count, result.similar_active_count) == (4, 1)
    assert result.median_sold_price == 125
    assert result.median_time_to_sale_days == pytest.approx(3)
    assert result.listing_age_ratio == pytest.approx(2)
    assert result.price_trend == PriceTrend.INCREASING
    assert result.trend_average_price_delta == 40
    assert result.seller_market_position == SellerMarketPosition.BELOW_MARKET


def test_no_market_at_all_still_answers(make_catalogue, make_listing):
    catalogue = make_catalogue([make_listing("alone", status="ACTIVE", days_ago=1)])
    result = PricingAdvisor(catalogue, clock=lambda: NOW).run("alone")
    assert result.diagnostic.direction_hint == "keep"
    assert result.diagnostic.market_state.median_sold_price is None


def test_only_active_listings_get_advice(make_catalogue, make_listing):
    advisor = PricingAdvisor(make_catalogue([make_listing("sold")]), clock=lambda: NOW)
    with pytest.raises(ValueError, match="not active"):
        advisor.run("sold")
    with pytest.raises(LookupError, match="not found"):
        advisor.run("missing")
