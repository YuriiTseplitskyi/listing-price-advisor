"""Seller-facing text in Ukrainian, from templates. No LLM is involved."""

from __future__ import annotations

from .schemas import (
    MarketState,
    PriceTrend,
    RepricingDiagnostic,
    RepricingExplanation,
    RepricingSignal,
)

MAX_REASONS = 3

HEADLINES = {
    RepricingSignal.UNDERPRICED_OPPORTUNITY: "Ціни на подібні товари зросли",
    RepricingSignal.STALE_LISTING: "Оголошення продається повільно",
    RepricingSignal.WELL_POSITIONED: "Явного сигналу для зміни ціни немає",
}

REASON_TEXT = {
    "recent_prices_rising": "За останні 7 днів ціни продажу подібних товарів зросли.",
    "inventory_pressure_light": "Зараз небагато активних подібних оголошень.",
    "seller_position_below_market": "Поточна ціна нижча за звичайні ціни продажу.",
    "market_label_hot": "Ринок для подібних товарів зараз активний.",
    "listing_age_above_market_norm": (
        "Оголошення активне довше, ніж зазвичай продаються подібні товари."
    ),
    "listing_active_more_than_two_weeks": "Оголошення активне вже понад два тижні.",
    "inventory_pressure_elevated": "Зараз багато активних подібних оголошень.",
    "sold_prices_softening": "Останні ціни продажу подібних товарів знижуються.",
    "no_explicit_repricing_trigger": (
        "Ринкові сигнали не вказують на потребу підвищити або знизити ціну."
    ),
    "price_within_market_band": "Поточна ціна в типовому діапазоні для подібних товарів.",
}


def format_number(value: float) -> str:
    return f"{round(value):,}".replace(",", " ")


def _trend_phrase(state: MarketState) -> str:
    days, delta = state.trend_recent_window_days, state.trend_average_price_delta
    if delta is not None and state.price_trend == PriceTrend.INCREASING:
        return f"Ціни на схожі товари за останні {days} днів зросли на {format_number(delta)}."
    if delta is not None and state.price_trend == PriceTrend.DECREASING:
        return f"Ціни на схожі товари за останні {days} днів знизилися на {format_number(-delta)}."
    return f"За останні {days} днів ціни на схожі товари істотно не змінилися."


def _summary(diagnostic: RepricingDiagnostic) -> str:
    state = diagnostic.market_state
    price, delta = diagnostic.suggested_price, diagnostic.suggested_price_delta

    if diagnostic.primary_signal == RepricingSignal.UNDERPRICED_OPPORTUNITY:
        if price is None:
            return f"{_trend_phrase(state)} Ваше оголошення зараз не виглядає вищим за ринок."
        return f"{_trend_phrase(state)} Ціну можна підняти до {format_number(price)}."

    if diagnostic.primary_signal == RepricingSignal.STALE_LISTING:
        days = round(state.listing_age_days or 0)
        if price is None or delta is None:
            return f"Ваш товар не продається протягом {days} днів, довше ніж схожі товари зазвичай."
        return (
            f"Ваш товар не продається протягом {days} днів. "
            f"Можна знизити ціну на {format_number(-delta)}, до {format_number(price)}, "
            "щоб пришвидшити продаж."
        )
    return f"{_trend_phrase(state)} Правила не радять змінювати ціну."


def build_explanation(diagnostic: RepricingDiagnostic) -> RepricingExplanation:
    return RepricingExplanation(
        headline=HEADLINES[diagnostic.primary_signal],
        summary=_summary(diagnostic),
        reasons=[REASON_TEXT[item.code] for item in diagnostic.reasoning][:MAX_REASONS],
    )
