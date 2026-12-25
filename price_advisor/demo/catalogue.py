"""Seeded generator of made-up listings.

Every brand, model, book title and price is invented. The numbers follow simple formulas chosen
to exercise the app, not to look like a real market.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import numpy as np

from price_advisor.retrieval import Listing

DEMO_NOW = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
DEMO_SEED = 7
HISTORY_DAYS = 60
RECENT_DAYS = 7

CONDITIONS = [
    ("новий, запакований", 1.0),
    ("стан як новий", 0.86),
    ("добрий стан", 0.72),
    ("помітні сліди користування", 0.52),
]
PHONES = [
    ("Zorvex Z5", 7200),
    ("Zorvex Z7 Pro", 13800),
    ("Kalyno One", 9400),
    ("Kalyno Max", 17500),
]
SNEAKERS = [("Tupalo Run 2", 2600), ("Tupalo Trail", 3300), ("Viholka Street", 1900)]
SETS = [("Kubrykon Маяк", 1500), ("Kubrykon Порт", 2300), ("Kubrykon Депо", 3100)]
BOOKS = [
    ("Сім ліхтарів і один кіт", 190),
    ("Атлас неіснуючих річок", 340),
    ("Годинникар з Кривої вежі", 230),
]
CHAIRS = [("Sydalko M1", 2900), ("Sydalko Ergo", 5200)]
CURIOS = ["статуетка сови", "мідний дзвоник", "порцелянова скринька", "дерев'яна маска"]

Draft = tuple[str, str, str, float]


def _pick(rng: np.random.Generator, options: list) -> tuple:
    return options[int(rng.integers(len(options)))]


def _phone(rng: np.random.Generator) -> Draft:
    (model, base), (condition, factor) = _pick(rng, PHONES), _pick(rng, CONDITIONS)
    storage = int(rng.choice([128, 256, 512]))
    battery = int(rng.integers(76, 101))
    box = rng.random() < 0.5
    price = base * factor * {128: 1.0, 256: 1.15, 512: 1.35}[storage]
    price *= (0.7 + 0.3 * battery / 100) * (1.04 if box else 1.0)
    extras = "коробка і зарядка в комплекті" if box else "без коробки"
    return (
        model.split()[0],
        f"Смартфон {model} {storage} ГБ",
        f"{condition}, батарея {battery}%, {extras}.",
        price,
    )


def _sneakers(rng: np.random.Generator) -> Draft:
    (model, base), (condition, factor) = _pick(rng, SNEAKERS), _pick(rng, CONDITIONS)
    size = int(rng.integers(36, 47))
    return model.split()[0], f"Кросівки {model}, розмір {size}", f"{condition}.", base * factor


def _set(rng: np.random.Generator) -> Draft:
    (model, base), box = _pick(rng, SETS), rng.random() < 0.6
    details = "усі деталі на місці, коробка є" if box else "усі деталі на місці, без коробки"
    return "Kubrykon", f"Конструктор {model}", f"{details}.", base * (1.0 if box else 0.85)


def _book(rng: np.random.Generator) -> Draft:
    (title, base), (condition, factor) = _pick(rng, BOOKS), _pick(rng, CONDITIONS)
    return "", f"Книга «{title}»", f"{condition}, українською.", base * (0.5 + factor / 2)


def _chair(rng: np.random.Generator) -> Draft:
    (model, base), (condition, factor) = _pick(rng, CHAIRS), _pick(rng, CONDITIONS)
    return "Sydalko", f"Крісло офісне {model}", f"{condition}, самовивіз.", base * factor


def _curio(rng: np.random.Generator) -> Draft:
    """Old one-of-a-kind items: the price says little, so the app should refuse them."""
    name = CURIOS[int(rng.integers(len(CURIOS)))]
    price = float(np.exp(rng.normal(np.log(900), 1.3)))
    return "", f"Вінтажна річ, {name}", "майстер невідомий, вік невідомий.", price


CATEGORIES: dict[str, tuple[Callable[[np.random.Generator], Draft], float]] = {
    "smartphones": (_phone, 0.30),
    "sneakers": (_sneakers, 0.20),
    "construction_sets": (_set, 0.17),
    "books": (_book, 0.17),
    "chairs": (_chair, 0.11),
    "curios": (_curio, 0.05),
}


def _active(listing_id: str, category: str, draft: Draft, age_days: float) -> Listing:
    brand, title, description, price = draft
    created_at = DEMO_NOW - timedelta(days=age_days)
    return Listing(
        listing_id=listing_id,
        title=title,
        description=description,
        category=category,
        status="ACTIVE",
        original_price=price,
        created_at=created_at,
        modified_at=created_at,
        brand=brand,
    )


# Three active listings with a known situation, one per answer of the advisor.
ADVISOR_CASES = [
    _active(
        "demo-raise",
        "construction_sets",
        ("Kubrykon", "Конструктор Kubrykon Порт", "усі деталі на місці, коробка є.", 2100),
        age_days=2,
    ),
    _active(
        "demo-lower",
        "smartphones",
        (
            "Zorvex",
            "Смартфон Zorvex Z7 Pro 256 ГБ",
            "добрий стан, батарея 88%, без коробки.",
            14200,
        ),
        age_days=26,
    ),
    _active(
        "demo-keep",
        "books",
        ("", "Книга «Атлас неіснуючих річок»", "добрий стан, українською.", 290),
        age_days=1,
    ),
]


def make_listings(count: int = 1200, seed: int = DEMO_SEED) -> list[Listing]:
    """Made-up listings sorted by creation date, with the advisor cases among them."""
    rng = np.random.default_rng(seed)
    names = list(CATEGORIES)
    shares = [CATEGORIES[name][1] for name in names]
    listings = list(ADVISOR_CASES)
    for number in range(count):
        category = names[int(rng.choice(len(names), p=shares))]
        brand, title, description, price = CATEGORIES[category][0](rng)
        price *= float(np.exp(rng.normal(0, 0.06)))
        age_days = HISTORY_DAYS * rng.random() ** 1.5
        days_live = min(float(rng.gamma(2.0, 3.0)), age_days)
        status = str(rng.choice(["SOLD", "DELETED", "ACTIVE"], p=[0.6, 0.2, 0.2]))
        created_at = DEMO_NOW - timedelta(days=age_days)
        modified_at = created_at if status == "ACTIVE" else created_at + timedelta(days=days_live)
        sold_price = None
        if status == "SOLD":
            sold_price = price * float(rng.uniform(0.92, 1.0))
            # Sets became more expensive in the last days: the advisor has a trend to find.
            recent = DEMO_NOW - modified_at <= timedelta(days=RECENT_DAYS)
            if category == "construction_sets" and recent:
                sold_price *= 1.2
        listings.append(
            Listing(
                listing_id=f"demo-{number:05d}",
                title=title,
                description=description,
                category=category,
                status=status,
                original_price=float(max(10, round(price, -1))),
                sold_price=None if sold_price is None else float(max(10, round(sold_price, -1))),
                created_at=created_at,
                modified_at=modified_at,
                brand=brand,
            )
        )
    return sorted(listings, key=lambda item: (item.created_at, item.listing_id))
