"""A heuristic confidence score and price interval for one prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ModelFeatureInput, PredictionConfidence


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(slots=True)
class ConfidenceArtifacts:
    mae: float
    p80_abs_error: float

    @classmethod
    def fit(cls, y_true: np.ndarray, y_pred: np.ndarray) -> ConfidenceArtifacts:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        abs_error = np.abs(y_true - y_pred)
        return cls(
            mae=float(np.mean(abs_error)) if abs_error.size else 0.0,
            p80_abs_error=float(np.quantile(abs_error, 0.8)) if abs_error.size else 0.0,
        )


def compute_prediction_confidence(
    *,
    model_input: ModelFeatureInput,
    predicted_price: float,
    artifacts: ConfidenceArtifacts | None,
) -> PredictionConfidence:
    present_blocks = [
        bool(model_input.bm25_feature_values),
        bool(model_input.extracted_features),
        bool(model_input.query_text_embedding),
        bool(model_input.query_image_embedding),
        bool(model_input.neighbor_text_embedding),
        bool(model_input.neighbor_image_embedding),
        bool(model_input.neighbor_price_features),
    ]
    coverage = sum(1.0 for flag in present_blocks if flag) / len(present_blocks)

    mean_distance = float(model_input.neighbor_price_features.get("neighbor_distance_mean", 0.5))
    min_distance = float(
        model_input.neighbor_price_features.get("neighbor_distance_min", mean_distance)
    )
    distance_component = 1.0 - _clamp((0.7 * mean_distance) + (0.3 * min_distance), 0.0, 1.0)

    weighted_mean = float(
        model_input.neighbor_price_features.get("neighbor_price_weighted_mean", predicted_price)
    )
    price_std = float(model_input.neighbor_price_features.get("neighbor_price_std", 0.0))
    dispersion_ratio = price_std / max(weighted_mean, 1.0)
    dispersion_component = 1.0 - _clamp(dispersion_ratio, 0.0, 1.0)

    if artifacts is None:
        calibration_component = 0.5
        base_abs_error = max(predicted_price * 0.18, 1.0)
    else:
        base_abs_error = max(artifacts.p80_abs_error, artifacts.mae, 1.0)
        calibration_component = 1.0 - _clamp(base_abs_error / max(predicted_price, 1.0), 0.0, 1.0)

    confidence_score = (
        0.30 * coverage
        + 0.30 * distance_component
        + 0.20 * dispersion_component
        + 0.20 * calibration_component
    )
    confidence_score = _clamp(confidence_score, 0.05, 0.98)

    error_multiplier = (
        1.0
        + 0.35 * (1.0 - coverage)
        + 0.35 * (1.0 - distance_component)
        + 0.2 * (1.0 - dispersion_component)
    )
    expected_abs_error = max(base_abs_error * error_multiplier, 1.0)
    interval_low = max(1.0, predicted_price - expected_abs_error)
    interval_high = max(interval_low + 1.0, predicted_price + expected_abs_error)

    if confidence_score >= 0.72:
        label = "high"
    elif confidence_score >= 0.48:
        label = "medium"
    else:
        label = "low"

    explanation = (
        f"coverage={coverage:.2f}, neighbor_distance={mean_distance:.4f}, "
        f"neighbor_dispersion={dispersion_ratio:.4f}"
    )
    return PredictionConfidence(
        score=round(confidence_score, 4),
        label=label,
        expected_abs_error=round(expected_abs_error, 2),
        interval_low=round(interval_low, 2),
        interval_high=round(interval_high, 2),
        explanation=explanation,
    )
