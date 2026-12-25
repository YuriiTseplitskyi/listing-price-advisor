"""Exact cosine search over text and image embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .contracts import (
    Neighbor,
    NeighborPriceSummary,
    RetrievalQuery,
    RetrievalResult,
    SearchConfig,
    SearchItem,
)


def _infer_embedding_dim(items: list[SearchItem], attribute: str) -> int:
    for item in items:
        vector = np.asarray(getattr(item, attribute), dtype=np.float32).reshape(-1)
        if vector.size:
            return int(vector.shape[0])
    return 0


def _vector_or_zeros(vector: np.ndarray | None, *, expected_dim: int) -> np.ndarray:
    if expected_dim <= 0:
        return np.zeros((0,), dtype=np.float32)
    if vector is None:
        return np.zeros((expected_dim,), dtype=np.float32)
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return np.zeros((expected_dim,), dtype=np.float32)
    if array.shape != (expected_dim,):
        raise ValueError(
            f"Embedding dimension mismatch. Expected {(expected_dim,)}, got {array.shape}."
        )
    return array


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Expected a 2D matrix for normalization.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return array / norms


def concat_embeddings(text_embeddings: np.ndarray, image_embeddings: np.ndarray) -> np.ndarray:
    if text_embeddings.shape[0] != image_embeddings.shape[0]:
        raise ValueError("Text and image embedding matrices must have the same row count.")
    return normalize_rows(
        np.concatenate([text_embeddings, image_embeddings], axis=1).astype(np.float32)
    )


def weighted_sum_embeddings(
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    *,
    text_weight: float,
    image_weight: float,
) -> np.ndarray:
    if text_embeddings.shape[0] != image_embeddings.shape[0]:
        raise ValueError(
            "Weighted-sum retrieval requires text/image embeddings with the same row count."
        )
    combined = (text_weight * text_embeddings) + (image_weight * image_embeddings)
    return normalize_rows(combined.astype(np.float32))


def build_retrieval_space(
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    *,
    retrieval_space: str,
    text_weight: float,
    image_weight: float,
) -> np.ndarray:
    text_dim = text_embeddings.shape[1]
    image_dim = image_embeddings.shape[1]
    if retrieval_space == "text":
        if text_dim == 0:
            raise ValueError("Text retrieval requested, but no text embeddings are available.")
        return normalize_rows(text_embeddings)
    if retrieval_space == "image":
        if image_dim == 0:
            raise ValueError("Image retrieval requested, but no image embeddings are available.")
        return normalize_rows(image_embeddings)
    if retrieval_space == "concat":
        if text_dim == 0:
            return normalize_rows(image_embeddings)
        if image_dim == 0:
            return normalize_rows(text_embeddings)
        return concat_embeddings(text_embeddings, image_embeddings)
    if retrieval_space == "weighted_sum":
        if text_dim == 0:
            return normalize_rows(image_embeddings)
        if image_dim == 0:
            return normalize_rows(text_embeddings)
        return weighted_sum_embeddings(
            text_embeddings,
            image_embeddings,
            text_weight=text_weight,
            image_weight=image_weight,
        )
    raise ValueError(f"Unsupported retrieval_space: {retrieval_space}")


def _as_query_matrix(vector: np.ndarray | None, *, expected_dim: int) -> np.ndarray | None:
    if expected_dim == 0:
        return np.zeros((1, 0), dtype=np.float32)
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    if array.shape[1] != expected_dim:
        raise ValueError(
            f"Query embedding dimension mismatch. Expected {expected_dim}, got {array.shape[1]}."
        )
    return array


def _price_summary(
    prices: np.ndarray, distances: np.ndarray, similarities: np.ndarray
) -> NeighborPriceSummary:
    if len(prices) == 0:
        return NeighborPriceSummary()

    weights = 1.0 / np.clip(distances, 1e-6, None)
    weighted_mean = float(np.sum(prices * weights) / np.clip(np.sum(weights), 1e-6, None))
    return NeighborPriceSummary(
        neighbor_count=int(len(prices)),
        weighted_mean=weighted_mean,
        median=float(np.median(prices)),
        minimum=float(np.min(prices)),
        maximum=float(np.max(prices)),
        stddev=float(np.std(prices)),
        mean_distance=float(np.mean(distances)),
        min_distance=float(np.min(distances)),
        max_similarity=float(np.max(similarities)),
        mean_similarity=float(np.mean(similarities)),
    )


@dataclass(slots=True)
class VectorSearchEngine:
    corpus_items: list[SearchItem]
    _text_matrix: np.ndarray = field(init=False, repr=False)
    _image_matrix: np.ndarray = field(init=False, repr=False)
    _indexes: dict[tuple, NearestNeighbors] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if not self.corpus_items:
            raise ValueError("corpus_items must not be empty.")
        text_dim = _infer_embedding_dim(self.corpus_items, "text_embedding")
        image_dim = _infer_embedding_dim(self.corpus_items, "image_embedding")
        if text_dim == 0 and image_dim == 0:
            raise ValueError("corpus_items must include at least one embedding space.")
        self._text_matrix = (
            normalize_rows(
                np.vstack(
                    [
                        _vector_or_zeros(item.text_embedding, expected_dim=text_dim).reshape(1, -1)
                        for item in self.corpus_items
                    ]
                )
            )
            if text_dim > 0
            else np.zeros((len(self.corpus_items), 0), dtype=np.float32)
        )
        self._image_matrix = (
            normalize_rows(
                np.vstack(
                    [
                        _vector_or_zeros(item.image_embedding, expected_dim=image_dim).reshape(
                            1, -1
                        )
                        for item in self.corpus_items
                    ]
                )
            )
            if image_dim > 0
            else np.zeros((len(self.corpus_items), 0), dtype=np.float32)
        )

    @property
    def text_matrix(self) -> np.ndarray:
        """Row-normalised text embeddings, in corpus order."""
        return self._text_matrix

    def search(self, query: RetrievalQuery, config: SearchConfig | None = None) -> RetrievalResult:
        config = config or SearchConfig()
        weights = {"text_weight": config.text_weight, "image_weight": config.image_weight}
        query_text = self._resolve_query_embedding(
            query.text_embedding,
            expected_dim=self._text_matrix.shape[1],
            retrieval_space=config.retrieval_space,
            modality="text",
        )
        query_image = self._resolve_query_embedding(
            query.image_embedding,
            expected_dim=self._image_matrix.shape[1],
            retrieval_space=config.retrieval_space,
            modality="image",
        )
        query_combined = build_retrieval_space(
            query_text, query_image, retrieval_space=config.retrieval_space, **weights
        )

        extra = 1 if config.exclude_self and query.listing_id else 0
        distances, indices = self._index(config).kneighbors(
            query_combined, n_neighbors=min(len(self.corpus_items), config.top_k + extra)
        )

        selected: list[int] = []
        neighbors: list[Neighbor] = []
        for index, distance in zip(indices[0].tolist(), distances[0].tolist(), strict=True):
            item = self.corpus_items[index]
            if config.exclude_self and query.listing_id and item.listing_id == query.listing_id:
                continue
            similarity = 1.0 - distance
            if similarity < config.min_similarity:
                continue
            selected.append(index)
            neighbors.append(Neighbor(item.listing_id, item.price, similarity, distance))
            if len(neighbors) >= config.top_k:
                break

        neighbor_distances = np.asarray([hit.distance for hit in neighbors], dtype=np.float32)
        return RetrievalResult(
            retrieval_space=config.retrieval_space,
            neighbors=neighbors,
            query_text_embedding=query_text[0],
            query_image_embedding=query_image[0],
            neighbor_text_embeddings=self._text_matrix[selected],
            neighbor_image_embeddings=self._image_matrix[selected],
            neighbor_distances=neighbor_distances,
            price_summary=_price_summary(
                np.asarray([hit.price for hit in neighbors], dtype=np.float32),
                neighbor_distances,
                1.0 - neighbor_distances,
            ),
        )

    def _index(self, config: SearchConfig) -> NearestNeighbors:
        key = (config.retrieval_space, config.text_weight, config.image_weight)
        if key not in self._indexes:
            matrix = build_retrieval_space(
                self._text_matrix,
                self._image_matrix,
                retrieval_space=config.retrieval_space,
                text_weight=config.text_weight,
                image_weight=config.image_weight,
            )
            self._indexes[key] = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
        return self._indexes[key]

    def _resolve_query_embedding(
        self,
        vector: np.ndarray | None,
        *,
        expected_dim: int,
        retrieval_space: str,
        modality: str,
    ) -> np.ndarray:
        if expected_dim == 0:
            return np.zeros((1, 0), dtype=np.float32)
        matrix = _as_query_matrix(vector, expected_dim=expected_dim)
        if matrix is not None:
            return matrix

        if retrieval_space in {"concat", "weighted_sum"}:
            raise ValueError(
                f"{modality}_embedding is required for retrieval_space='{retrieval_space}' "
                "when that modality exists in the corpus."
            )
        if retrieval_space == modality:
            raise ValueError(
                f"{modality}_embedding is required for retrieval_space='{retrieval_space}'."
            )
        return np.zeros((1, expected_dim), dtype=np.float32)
