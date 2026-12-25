"""Inputs and outputs of the comparable search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

RetrievalSpace = Literal["text", "image", "concat", "weighted_sum"]


def empty_vector() -> np.ndarray:
    return np.zeros((0,), dtype=np.float32)


@dataclass(slots=True)
class SearchItem:
    listing_id: str
    price: float
    text_embedding: np.ndarray = field(default_factory=empty_vector)
    image_embedding: np.ndarray = field(default_factory=empty_vector)


@dataclass(slots=True)
class RetrievalQuery:
    listing_id: str = ""
    text_embedding: np.ndarray | None = None
    image_embedding: np.ndarray | None = None


@dataclass(slots=True)
class SearchConfig:
    top_k: int = 25
    retrieval_space: RetrievalSpace = "weighted_sum"
    text_weight: float = 0.7
    image_weight: float = 0.3
    exclude_self: bool = True
    min_similarity: float = 0.0


@dataclass(slots=True)
class NeighborPriceSummary:
    neighbor_count: int = 0
    weighted_mean: float = 0.0
    median: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0
    stddev: float = 0.0
    mean_distance: float = 0.0
    min_distance: float = 0.0
    max_similarity: float = 0.0
    mean_similarity: float = 0.0

    def as_feature_dict(self) -> dict[str, float]:
        return {
            "neighbor_count": float(self.neighbor_count),
            "neighbor_price_weighted_mean": self.weighted_mean,
            "neighbor_price_median": self.median,
            "neighbor_price_min": self.minimum,
            "neighbor_price_max": self.maximum,
            "neighbor_price_std": self.stddev,
            "neighbor_distance_mean": self.mean_distance,
            "neighbor_distance_min": self.min_distance,
            "neighbor_similarity_max": self.max_similarity,
            "neighbor_similarity_mean": self.mean_similarity,
        }


@dataclass(slots=True)
class Neighbor:
    listing_id: str
    price: float
    similarity: float
    distance: float


@dataclass(slots=True)
class RetrievalResult:
    retrieval_space: RetrievalSpace
    neighbors: list[Neighbor]
    query_text_embedding: np.ndarray
    query_image_embedding: np.ndarray
    neighbor_text_embeddings: np.ndarray
    neighbor_image_embeddings: np.ndarray
    neighbor_distances: np.ndarray
    price_summary: NeighborPriceSummary
