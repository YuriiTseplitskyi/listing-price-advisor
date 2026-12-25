"""The catalogue: listings, their embeddings and the search indexes built from them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from price_advisor.confidence import CategoryPriceProfile, SimilarProductEvidence
from price_advisor.confidence.adaptive import months_ago

from .bm25 import BM25Index
from .contracts import RetrievalResult, SearchItem, empty_vector
from .engine import VectorSearchEngine


@dataclass(slots=True)
class Listing:
    listing_id: str
    title: str
    description: str
    category: str
    status: str
    original_price: float
    created_at: datetime
    modified_at: datetime
    sold_price: float | None = None
    brand: str = ""

    @property
    def price(self) -> float:
        """The sale price when the item was sold, the asking price otherwise."""
        return self.original_price if self.sold_price is None else self.sold_price

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.description}".strip()


def _row(matrix: np.ndarray | None, index: int) -> np.ndarray:
    return empty_vector() if matrix is None else np.asarray(matrix[index], dtype=np.float32)


class Catalogue:
    def __init__(
        self,
        listings: Sequence[Listing],
        text_embeddings: np.ndarray,
        image_embeddings: np.ndarray | None = None,
    ) -> None:
        if len(listings) != len(text_embeddings):
            raise ValueError("Every listing needs exactly one text embedding.")
        self.listings = list(listings)
        self.index_by_id = {item.listing_id: i for i, item in enumerate(self.listings)}
        self.items = [
            SearchItem(
                listing_id=item.listing_id,
                price=item.price,
                text_embedding=_row(text_embeddings, index),
                image_embedding=_row(image_embeddings, index),
            )
            for index, item in enumerate(self.listings)
        ]
        self.engine = VectorSearchEngine(self.items)
        self.title_bm25 = BM25Index.from_texts(item.title for item in self.listings)
        self.description_bm25 = BM25Index.from_texts(item.description for item in self.listings)

    def __len__(self) -> int:
        return len(self.listings)

    def get(self, listing_id: str) -> Listing:
        index = self.index_by_id.get(listing_id)
        if index is None:
            raise LookupError(f"Listing not found: {listing_id}")
        return self.listings[index]

    def embeddings_of(self, listing_id: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        item = self.items[self.index_by_id[listing_id]]
        return (
            item.text_embedding if item.text_embedding.size else None,
            item.image_embedding if item.image_embedding.size else None,
        )

    def evidence(self, result: RetrievalResult) -> list[SimilarProductEvidence]:
        """Turn search hits into the dated price evidence that the confidence rules read."""
        return [
            SimilarProductEvidence(
                listing_id=hit.listing_id,
                price=hit.price,
                dated_at=self.get(hit.listing_id).modified_at,
                similarity=hit.similarity,
            )
            for hit in result.neighbors
        ]

    def majority(self, result: RetrievalResult, attribute: str) -> str:
        """The most common category or brand among the search hits."""
        values = [getattr(self.get(hit.listing_id), attribute) for hit in result.neighbors]
        counts = Counter(value for value in values if value)
        return counts.most_common(1)[0][0] if counts else ""

    def category_profile(
        self, category: str, reference_date: datetime
    ) -> CategoryPriceProfile | None:
        rows = [item for item in self.listings if category and item.category == category]
        if not rows:
            return None
        p25, median, p75 = np.quantile([item.price for item in rows], [0.25, 0.5, 0.75])
        return CategoryPriceProfile(
            category=category,
            median_price=float(median),
            p25_price=float(p25),
            p75_price=float(p75),
            typical_range_ratio=float(max(p75 / max(p25, 1.0), 1.0)),
            popularity_reference_6m=sum(
                item.modified_at <= reference_date
                and months_ago(reference_date, item.modified_at) <= 6
                for item in rows
            ),
        )
