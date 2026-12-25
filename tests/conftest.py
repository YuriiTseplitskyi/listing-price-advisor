from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from price_advisor.demo.build import DemoApp, build_demo
from price_advisor.retrieval import Catalogue, Listing

NOW = datetime(2026, 4, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for name in ("PRICE_ADVISOR_LLM", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def demo() -> DemoApp:
    return build_demo()


@pytest.fixture
def make_listing():
    def build(listing_id, price=100.0, *, status="SOLD", days_ago=5.0, days_live=3.0, **fields):
        created_at = NOW - timedelta(days=days_ago)
        sold = status == "SOLD"
        return Listing(
            listing_id=listing_id,
            title=fields.pop("title", "лампа настільна"),
            description=fields.pop("description", "синя"),
            category=fields.pop("category", "lamps"),
            status=status,
            original_price=price,
            sold_price=price if sold else None,
            created_at=created_at,
            modified_at=created_at + timedelta(days=days_live) if sold else created_at,
            **fields,
        )

    return build


@pytest.fixture
def make_catalogue():
    def build(listings, vectors=None):
        if vectors is None:
            vectors = np.ones((len(listings), 2), dtype=np.float32)
        return Catalogue(listings, np.asarray(vectors, dtype=np.float32))

    return build
