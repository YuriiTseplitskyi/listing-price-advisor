"""Search for comparable listings: vector search, BM25 and the catalogue that holds both."""

from .bm25 import BM25Index
from .catalogue import Catalogue, Listing
from .contracts import (
    Neighbor,
    NeighborPriceSummary,
    RetrievalQuery,
    RetrievalResult,
    SearchConfig,
    SearchItem,
)
from .engine import VectorSearchEngine

__all__ = [
    "BM25Index",
    "Catalogue",
    "Listing",
    "Neighbor",
    "NeighborPriceSummary",
    "RetrievalQuery",
    "RetrievalResult",
    "SearchConfig",
    "SearchItem",
    "VectorSearchEngine",
]
