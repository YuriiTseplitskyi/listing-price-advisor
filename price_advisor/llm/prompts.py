"""Prompt and JSON schema of the explanation step."""

from __future__ import annotations

import json
from statistics import median
from typing import Any

from .contracts import FeatureImpact, PricingLLMInput

SYSTEM_PROMPT = """
You are a pricing explanation assistant for a used-goods marketplace.

You receive:
- a target listing,
- retrieved comparable listings (sold ones and ones only offered),
- a baseline price estimate,
- SHAP-style feature impacts.

Your job is to produce one final recommended price and a concise seller-facing explanation.

Pricing approach:
- Use the comparable listings and the baseline estimate as the main anchor for the overall price direction.
- Use seller-visible attribute impacts only as hidden adjustment signals around that anchor.
- Do not let one attribute override the overall market direction unless the evidence clearly supports it.

Output rules:
- Return valid JSON only and follow the response schema exactly.
- Write all seller-facing text only in Ukrainian.
- Refer to the market only in a generic way such as "схожі пропозиції", "ринок", "схожі продажі". Do not cite exact similar products, their titles, or their descriptions.
- Mention only seller-visible attributes such as стан, бренд, модель товару, пам'ять, батарея, комплектація, матеріал, розмір, мова, рік, пошкодження, коробка, зарядка, аксесуари. If an attribute is not seller-visible, do not expose it.
- Do not mention model names, algorithm names, SHAP, feature names, internal fields, ids, scores, prompt payload structure, or any analytical wording such as "importance", "weight", "impact score", or "signal score".
- Do not use mathematical or analytical terms in seller-facing text, including "median", "average", "ratio", "distribution", "percentile", "standard deviation", "correlation", "coefficient", "formula", "calculation", or "probability".
- Keep the explanation simple, natural, and short. It should sound like marketplace guidance for an average seller, not technical analysis.
- Use at most 5 sentences across all user-facing explanation fields combined.
- `summary_uk` should be 2 or 3 short sentences and follow this order: 1) simple market range, 2) whether the recommendation is lower, higher, or close to that range, 3) a short reason based on seller-visible attributes.
- Start with a simple market range sentence such as "Схожі товари продаються приблизно в межах X-Y гривень."
- Do not end with a repetitive concluding sentence that restates the same price position.
""".strip()


OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "name": "pricing_llm_output",
    "description": "Final seller-facing price recommendation in Ukrainian.",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "final_price": {"type": "number"},
            "confidence": {
                "type": "string",
                "enum": ["низька", "середня", "висока"],
            },
            "summary_uk": {"type": "string"},
            "detailed_explanation_uk": {"type": "string"},
            "feature_reasons": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "attribute_label": {"type": "string"},
                        "attribute_value": {"type": "string"},
                        "impact": {
                            "type": "string",
                            "enum": ["підвищує", "знижує", "майже не впливає"],
                        },
                        "explanation_uk": {"type": "string"},
                    },
                    "required": [
                        "attribute_label",
                        "attribute_value",
                        "impact",
                        "explanation_uk",
                    ],
                },
            },
        },
        "required": [
            "final_price",
            "confidence",
            "summary_uk",
            "detailed_explanation_uk",
            "feature_reasons",
        ],
    },
}


_INTERNAL_FEATURE_PREFIXES = (
    "bm25_",
    "neighbor_",
    "query_",
    "text_",
    "image_",
    "retrieval_",
)

_NON_USER_VISIBLE_FEATURE_TOKENS = (
    "distance",
    "similarity",
    "median",
    "mean",
    "std",
    "count",
    "min",
    "max",
    "weighted",
    "embedding",
    "score",
    "confidence",
    "word",
    "char",
    "svd",
)


def _fallback_attribute_label(feature_name: str) -> str:
    normalized = feature_name.strip("_")
    known_labels = {
        "brand": "Бренд",
        "model": "Модель",
        "storage_gb": "Пам'ять",
        "condition": "Стан",
        "condition_ordinal": "Стан",
        "battery_percent": "Батарея",
        "battery_cycles": "Батарея",
        "box_included": "Коробка",
        "charger_included": "Зарядка",
        "photo_count": "Фото",
        "language": "Мова",
        "year": "Рік",
        "material": "Матеріал",
        "size": "Розмір",
        "damage": "Пошкодження",
        "book_language": "Мова",
        "author": "Автор",
        "isbn": "ISBN",
    }
    if normalized in known_labels:
        return known_labels[normalized]
    return normalized.replace("_", " ").strip().capitalize()


def _is_seller_visible_feature(item: FeatureImpact) -> bool:
    feature_name = item.feature_name.strip()
    normalized = feature_name.lower()
    if not feature_name:
        return False
    if any(normalized.startswith(prefix) for prefix in _INTERNAL_FEATURE_PREFIXES):
        return False
    if any(token in normalized for token in _NON_USER_VISIBLE_FEATURE_TOKENS):
        return False
    return bool(item.display_name.strip())


def _seller_visible_feature_impacts(
    items: list[FeatureImpact], limit: int = 6
) -> list[dict[str, Any]]:
    visible_items = [item for item in items if _is_seller_visible_feature(item)]
    ordered = sorted(visible_items, key=lambda item: abs(item.shap_value), reverse=True)
    feature_rows: list[dict[str, Any]] = []
    for item in ordered[:limit]:
        feature_rows.append(
            {
                "attribute_label": item.display_name.strip()
                or _fallback_attribute_label(item.feature_name),
                "attribute_value": item.feature_value,
                "impact_hint": (
                    "up" if item.shap_value > 0 else "down" if item.shap_value < 0 else "neutral"
                ),
                "relative_strength": round(abs(item.shap_value), 4),
            }
        )
    return feature_rows


def build_prompt_payload(request: PricingLLMInput) -> dict[str, Any]:
    prices = [item.price for item in request.comparables]
    median_price = median(prices) if prices else request.model_price
    min_price = min(prices) if prices else request.model_price
    max_price = max(prices) if prices else request.model_price
    avg_price = (sum(prices) / len(prices)) if prices else request.model_price

    return {
        "target_listing": {
            "title": request.target_title,
            "description": request.target_description,
            "category_hint": request.category_hint,
            "brand_hint": request.brand_hint,
            "currency": request.currency,
        },
        "baseline_estimate": {
            "price": request.model_price,
        },
        "market_context": {
            "count": len(request.comparables),
            "price_summary": {
                "min_price": round(min_price, 2),
                "median_price": round(median_price, 2),
                "avg_price": round(avg_price, 2),
                "max_price": round(max_price, 2),
            },
            "products": [
                {
                    "title": item.title,
                    "description": item.description,
                    "price": item.price,
                }
                for item in request.comparables
            ],
        },
        "attribute_impacts": {
            "count": len(request.feature_impacts),
            "seller_visible_impacts": _seller_visible_feature_impacts(request.feature_impacts),
        },
        "pricing_logic_hint": {
            "main_anchor": "market examples and baseline estimate define the general price direction",
            "adjustment_rule": "seller-visible attributes may move the recommendation slightly upward or downward",
        },
        "writing_requirements": {
            "language": "Ukrainian only",
            "summary_style_example_uk": (
                "Схожі товари продаються приблизно в межах 190-350 гривень. "
                "Ваша ціна трохи вища, адже товар у кращому стані або з кращою комплектацією."
            ),
            "summary_structure_uk": (
                "1) коротка ринкова рамка з діапазоном цін; "
                "2) чи ціна вища, нижча або близька до ринку; "
                "3) коротке пояснення через характеристики товару"
            ),
            "summary_max_sentences": 3,
            "max_total_sentences": 5,
            "target_reader": "average marketplace seller without technical background",
            "forbidden_in_output": [
                "назви моделей алгоритмів",
                "внутрішні назви ознак",
                "SHAP",
                "SHAP values",
                "importance scores",
                "impact scores",
                "математичні терміни",
                "median",
                "average",
                "ratio",
                "distribution",
                "percentile",
                "standard deviation",
                "correlation",
                "formula",
                "calculation",
                "probability",
                "ID оголошень",
                "точні назви або описи схожих товарів",
                "прямі посилання на конкретні схожі товари",
            ],
        },
    }


def build_messages(request: PricingLLMInput) -> list[dict[str, Any]]:
    payload = build_prompt_payload(request)
    user_prompt = (
        "Use this listing context to produce the final seller-facing price recommendation.\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{user_prompt}{json.dumps(payload, ensure_ascii=False)}",
        },
    ]
