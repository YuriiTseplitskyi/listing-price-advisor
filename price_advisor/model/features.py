"""One sparse feature matrix from text, embedding and neighbour-price blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer

from price_advisor.retrieval import RetrievalResult

from .contracts import ModelFeatureInput


def _humanize(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def _to_feature_dict(item: ModelFeatureInput) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for feature_name, feature_value in zip(
        item.bm25_feature_names, item.bm25_feature_values, strict=True
    ):
        payload[f"bm25::{feature_name}"] = float(feature_value)
    for feature_name, feature_value in item.extracted_features.items():
        payload[f"extracted::{feature_name}"] = feature_value
    for feature_name, feature_value in item.neighbor_price_features.items():
        payload[f"neighbor_price::{feature_name}"] = float(feature_value)
    for feature_name, feature_value in item.context_features.items():
        payload[f"context::{feature_name}"] = feature_value
    return payload


def _aggregate_weighted(embeddings: np.ndarray, distances: np.ndarray) -> list[float]:
    if embeddings.size == 0:
        return []
    matrix = np.asarray(embeddings, dtype=np.float32)
    distance_array = np.asarray(distances, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D neighbor embeddings, got shape {matrix.shape}")
    if distance_array.ndim != 1 or distance_array.shape[0] != matrix.shape[0]:
        raise ValueError("Neighbor distances must align with neighbor embeddings.")
    weights = 1.0 / np.maximum(distance_array, 1e-6)
    weights = weights / np.clip(np.sum(weights), 1e-6, None)
    aggregated = np.sum(matrix * weights[:, None], axis=0)
    norm = np.linalg.norm(aggregated)
    if norm > 1e-12:
        aggregated = aggregated / norm
    return aggregated.astype(np.float32).tolist()


def build_model_feature_input(
    *,
    retrieval_result: RetrievalResult,
    bm25_feature_names: list[str],
    bm25_feature_values: list[float],
    item_id: str = "",
    extracted_features: dict[str, Any] | None = None,
    feature_display_names: dict[str, str] | None = None,
    context_features: dict[str, Any] | None = None,
) -> ModelFeatureInput:
    return ModelFeatureInput(
        item_id=item_id,
        bm25_feature_names=list(bm25_feature_names),
        bm25_feature_values=[float(value) for value in bm25_feature_values],
        extracted_features=dict(extracted_features or {}),
        feature_display_names=dict(feature_display_names or {}),
        query_text_embedding=retrieval_result.query_text_embedding.tolist(),
        query_image_embedding=retrieval_result.query_image_embedding.tolist(),
        neighbor_text_embedding=_aggregate_weighted(
            retrieval_result.neighbor_text_embeddings,
            retrieval_result.neighbor_distances,
        ),
        neighbor_image_embedding=_aggregate_weighted(
            retrieval_result.neighbor_image_embeddings,
            retrieval_result.neighbor_distances,
        ),
        neighbor_price_features=retrieval_result.price_summary.as_feature_dict(),
        context_features=dict(context_features or {}),
    )


def _dense_block(inputs: list[ModelFeatureInput], attribute: str) -> np.ndarray:
    rows = [list(getattr(item, attribute)) for item in inputs]
    max_dim = max((len(row) for row in rows), default=0)
    if max_dim == 0:
        return np.zeros((len(inputs), 0), dtype=np.float32)
    matrix = np.zeros((len(inputs), max_dim), dtype=np.float32)
    for row_index, row in enumerate(rows):
        if row:
            matrix[row_index, : len(row)] = np.asarray(row, dtype=np.float32)
    return matrix


@dataclass(slots=True)
class FeatureAssembler:
    vectorizer: DictVectorizer | None = None
    feature_names: list[str] = field(default_factory=list)

    def fit(self, inputs: list[ModelFeatureInput]) -> csr_matrix:
        self.vectorizer = DictVectorizer(sparse=True)
        sparse_block = self.vectorizer.fit_transform([_to_feature_dict(item) for item in inputs])
        dense_blocks, dense_names = self._dense_blocks(inputs)
        matrix = self._stack(sparse_block, dense_blocks)
        self.feature_names = self.vectorizer.get_feature_names_out().tolist() + dense_names
        return matrix

    def transform(self, inputs: list[ModelFeatureInput]) -> csr_matrix:
        if self.vectorizer is None:
            raise RuntimeError("FeatureAssembler must be fit before transform.")
        sparse_block = self.vectorizer.transform([_to_feature_dict(item) for item in inputs])
        dense_blocks, _ = self._dense_blocks(inputs)
        return self._stack(sparse_block, dense_blocks)

    def _dense_blocks(self, inputs: list[ModelFeatureInput]) -> tuple[list[np.ndarray], list[str]]:
        blocks: list[np.ndarray] = []
        names: list[str] = []
        dense_specs = [
            ("query_text", "query_text_embedding"),
            ("query_image", "query_image_embedding"),
            ("neighbor_text", "neighbor_text_embedding"),
            ("neighbor_image", "neighbor_image_embedding"),
        ]
        for prefix, attribute in dense_specs:
            matrix = _dense_block(inputs, attribute)
            if matrix.shape[1] == 0:
                continue
            blocks.append(matrix)
            names.extend(f"{prefix}::{index:04d}" for index in range(matrix.shape[1]))
        return blocks, names

    def _stack(self, sparse_block: csr_matrix, dense_blocks: list[np.ndarray]) -> csr_matrix:
        blocks: list[csr_matrix] = [sparse_block]
        for dense_block in dense_blocks:
            blocks.append(csr_matrix(dense_block))
        return hstack(blocks, format="csr")


def describe_feature(item: ModelFeatureInput, column: str) -> tuple[str, str, str] | None:
    """Name, value and display name of a matrix column, or None when it is not about this item.

    A text feature is one-hot encoded, so `context::category=books` says nothing about a phone.
    """
    group, _, feature = column.partition("::")
    name, _, category = feature.partition("=")
    values = {
        "bm25": dict(zip(item.bm25_feature_names, item.bm25_feature_values, strict=True)),
        "neighbor_price": item.neighbor_price_features,
        "extracted": item.extracted_features,
        "context": item.context_features,
    }.get(group, {})
    value = str(values.get(name, ""))
    if category and category != value:
        return None
    return name, value, item.feature_display_names.get(name) or _humanize(name)
