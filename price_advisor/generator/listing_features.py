"""Features read from the listing text with regular expressions and BM25."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from price_advisor.retrieval import BM25Index

GB_RE = re.compile(r"(\d{2,4})\s*(?:gb|гб)", re.IGNORECASE)
BATTERY_PERCENT_RE = re.compile(r"(\d{2,3})\s*%")
BATTERY_CYCLES_RE = re.compile(r"(\d{1,4})\s*(?:cycles|цикл)", re.IGNORECASE)

BOX_KEYWORDS = ("короб", "box")
CHARGER_KEYWORDS = ("заряд", "charger", "кабель", "cable")
NEW_KEYWORDS = ("нов", "new")
LIKE_NEW_KEYWORDS = ("як нов", "like new", "ідеальн", "ideal")
GOOD_KEYWORDS = ("добрий", "good", "гарний", "хорош")


def build_query_text(title: str, description: str) -> str:
    return f"{title.strip()}\n{description.strip()}".strip()


def _contains_any(text: str, keywords: tuple[str, ...]) -> int:
    normalized = text.lower()
    return 1 if any(keyword in normalized for keyword in keywords) else 0


def extract_listing_features(
    *,
    title: str,
    description: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    combined_text = build_query_text(title, description)
    word_count = len(combined_text.split())
    title_word_count = len(title.split())
    storage_match = GB_RE.search(combined_text)
    battery_percent = BATTERY_PERCENT_RE.search(combined_text)
    battery_cycles = BATTERY_CYCLES_RE.search(combined_text)

    extracted_features: dict[str, Any] = {
        "title_word_count": title_word_count,
        "description_word_count": max(word_count - title_word_count, 0),
        "digit_count": sum(char.isdigit() for char in combined_text),
        "storage_gb": 0 if storage_match is None else int(storage_match.group(1)),
        "battery_percent": 0 if battery_percent is None else int(battery_percent.group(1)),
        "battery_cycles": 0 if battery_cycles is None else int(battery_cycles.group(1)),
        "box_included": _contains_any(combined_text, BOX_KEYWORDS),
        "charger_included": _contains_any(combined_text, CHARGER_KEYWORDS),
        "condition_new": _contains_any(combined_text, NEW_KEYWORDS),
        "condition_like_new": _contains_any(combined_text, LIKE_NEW_KEYWORDS),
        "condition_good": _contains_any(combined_text, GOOD_KEYWORDS),
    }
    feature_display_names = {
        "title_word_count": "Слова в заголовку",
        "description_word_count": "Слова в описі",
        "digit_count": "Кількість цифр",
        "storage_gb": "Пам'ять",
        "battery_percent": "Стан батареї",
        "battery_cycles": "Цикли батареї",
        "box_included": "Коробка",
        "charger_included": "Зарядка",
        "condition_new": "Новий стан",
        "condition_like_new": "Стан як новий",
        "condition_good": "Добрий стан",
    }
    return extracted_features, feature_display_names


BM25_FEATURE_NAMES = [
    "bm25_title_top1",
    "bm25_title_top5_mean",
    "bm25_description_top1",
    "bm25_description_top5_mean",
    "bm25_combined_top1",
    "bm25_combined_top5_mean",
]


def build_bm25_feature_block(
    *,
    title: str,
    description: str,
    retrieved_indices: list[int],
    title_index: BM25Index,
    description_index: BM25Index,
) -> tuple[list[str], list[float]]:
    """How close the wording of the retrieved listings is to the query."""
    if not retrieved_indices:
        return list(BM25_FEATURE_NAMES), [0.0] * len(BM25_FEATURE_NAMES)

    title_scores = title_index.score(title)[retrieved_indices]
    description_scores = description_index.score(description or title)[retrieved_indices]
    combined = 0.65 * title_scores + 0.35 * description_scores
    values: list[float] = []
    for scores in (title_scores, description_scores, combined):
        ordered = np.sort(scores)[::-1]
        values.extend([float(ordered[0]), float(np.mean(ordered[:5]))])
    return list(BM25_FEATURE_NAMES), values
