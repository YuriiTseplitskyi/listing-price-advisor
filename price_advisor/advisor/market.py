"""Similar sold and active listings, and the market signals computed from them."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from price_advisor.retrieval import Catalogue, Listing, RetrievalQuery, SearchConfig

from .schemas import MarketState, MarketTemperature, PriceTrend, SellerMarketPosition

SECONDS_PER_DAY = 24 * 60 * 60
COHORT_COLUMNS = [
    "listing_id",
    "title",
    "status",
    "similarity",
    "price",
    "modified_at",
    "time_to_sale_days",
]


@dataclass(slots=True)
class ListingCohorts:
    listing: Listing
    sold: pd.DataFrame
    active: pd.DataFrame


def build_listing_cohorts(
    catalogue: Catalogue, listing_id: str, *, top_k: int = 20
) -> ListingCohorts:
    """The most similar sold and active listings of the same category."""
    listing = catalogue.get(listing_id)
    text_embedding, image_embedding = catalogue.embeddings_of(listing_id)
    space = "text" if image_embedding is None else "weighted_sum"
    if image_embedding is not None and text_embedding.size != image_embedding.size:
        space = "concat"
    result = catalogue.engine.search(
        RetrievalQuery(listing_id, text_embedding, image_embedding),
        SearchConfig(top_k=len(catalogue), retrieval_space=space),
    )

    rows = []
    for hit in result.neighbors:
        other = catalogue.get(hit.listing_id)
        if other.category != listing.category:
            continue
        days = (other.modified_at - other.created_at).total_seconds() / SECONDS_PER_DAY
        rows.append(
            {
                "listing_id": other.listing_id,
                "title": other.title,
                "status": other.status,
                "similarity": hit.similarity,
                "price": other.price,
                "modified_at": other.modified_at,
                "time_to_sale_days": days if other.status == "SOLD" else None,
            }
        )
    frame = pd.DataFrame(rows, columns=COHORT_COLUMNS)
    return ListingCohorts(
        listing=listing,
        sold=frame[frame["status"] == "SOLD"].head(top_k).reset_index(drop=True),
        active=frame[frame["status"] == "ACTIVE"].head(top_k).reset_index(drop=True),
    )


def _quantile(frame: pd.DataFrame, column: str, quantile: float) -> float | None:
    series = pd.to_numeric(frame[column], errors="coerce").dropna()
    return None if series.empty else float(series.quantile(quantile))


def compute_inventory_pressure(active_count: int, sold_count: int) -> float | None:
    """Active listings per sold one: how crowded the market is."""
    if active_count == 0 and sold_count == 0:
        return None
    return active_count / max(sold_count, 1)


def compute_listing_age_ratio(
    listing_age_days: float | None, median_time_to_sale_days: float | None
) -> float | None:
    """The age of the listing against the usual time to sale."""
    if listing_age_days is None or not median_time_to_sale_days or median_time_to_sale_days <= 0:
        return None
    return listing_age_days / median_time_to_sale_days


@dataclass(slots=True)
class TrendDetails:
    trend: PriceTrend | None = None
    older_median: float | None = None
    recent_median: float | None = None

    @property
    def delta(self) -> float | None:
        if self.older_median is None or self.recent_median is None:
            return None
        return self.recent_median - self.older_median


def compute_price_trend(sold: pd.DataFrame, *, recent_window_days: int = 7) -> TrendDetails:
    """Median sale price of the last days against the median before them, with a 5 % dead band."""
    if len(sold) < 4:
        return TrendDetails()
    dates = pd.to_datetime(sold["modified_at"], utc=True)
    recent_mask = dates >= dates.max() - pd.Timedelta(days=recent_window_days)
    older, recent = sold.loc[~recent_mask, "price"], sold.loc[recent_mask, "price"]
    if older.empty or recent.empty:
        return TrendDetails()

    older_median, recent_median = float(older.median()), float(recent.median())
    change = (recent_median - older_median) / max(abs(older_median), 1e-9)
    trend = PriceTrend.STABLE
    if change > 0.05:
        trend = PriceTrend.INCREASING
    elif change < -0.05:
        trend = PriceTrend.DECREASING
    return TrendDetails(trend, older_median, recent_median)


def derive_market_label(state: MarketState) -> MarketTemperature:
    pressure, age_ratio, trend = (
        state.inventory_pressure,
        state.listing_age_ratio,
        state.price_trend,
    )
    if pressure is None and state.similar_sold_count == 0:
        return MarketTemperature.UNKNOWN
    if pressure is not None and pressure <= 0.75:
        if trend == PriceTrend.INCREASING or (age_ratio is not None and age_ratio < 1.0):
            return MarketTemperature.HOT
    if pressure is not None and pressure >= 1.5:
        if trend == PriceTrend.DECREASING or (age_ratio is not None and age_ratio > 1.25):
            return MarketTemperature.COLD
    if age_ratio is not None and age_ratio > 1.75:
        return MarketTemperature.COLD
    return MarketTemperature.NORMAL


def derive_seller_position(state: MarketState) -> SellerMarketPosition:
    """The price against the middle half of the sales, or against the active median +-5 %."""
    if state.p25_sold_price is not None and state.p75_sold_price is not None:
        low, high = state.p25_sold_price, state.p75_sold_price
    elif state.median_active_price is not None:
        low, high = state.median_active_price * 0.95, state.median_active_price * 1.05
    else:
        return SellerMarketPosition.UNKNOWN
    if state.current_price is None:
        return SellerMarketPosition.UNKNOWN
    if state.current_price < low:
        return SellerMarketPosition.BELOW_MARKET
    if state.current_price > high:
        return SellerMarketPosition.ABOVE_MARKET
    return SellerMarketPosition.IN_MARKET


def build_market_state(cohorts: ListingCohorts, now: datetime) -> MarketState:
    listing, sold, active = cohorts.listing, cohorts.sold, cohorts.active
    age_days = (now - listing.created_at).total_seconds() / SECONDS_PER_DAY
    time_to_sale = _quantile(sold, "time_to_sale_days", 0.5)
    trend = compute_price_trend(sold)
    state = MarketState(
        listing_id=listing.listing_id,
        category=listing.category,
        current_price=listing.original_price,
        listing_age_days=age_days,
        similar_sold_count=len(sold),
        similar_active_count=len(active),
        median_sold_price=_quantile(sold, "price", 0.5),
        p25_sold_price=_quantile(sold, "price", 0.25),
        p75_sold_price=_quantile(sold, "price", 0.75),
        median_active_price=_quantile(active, "price", 0.5),
        median_time_to_sale_days=time_to_sale,
        inventory_pressure=compute_inventory_pressure(len(active), len(sold)),
        listing_age_ratio=compute_listing_age_ratio(age_days, time_to_sale),
        price_trend=trend.trend,
        trend_older_median_sold_price=trend.older_median,
        trend_recent_median_sold_price=trend.recent_median,
        trend_average_price_delta=trend.delta,
    )
    state.market_label = derive_market_label(state)
    state.seller_market_position = derive_seller_position(state)
    return state
