"""LightGBM price model with SHAP-style contributions for each prediction."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from lightgbm import LGBMRegressor
from scipy import sparse

from .confidence import ConfidenceArtifacts, compute_prediction_confidence
from .contracts import ModelFeatureInput, ModelPrediction, PricingTrainingExample, ShapValue
from .features import FeatureAssembler, describe_feature


def _log1p(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(values, dtype=float))


def _exp1m(values: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.asarray(values, dtype=float)), 1.0, None)


@dataclass(slots=True)
class LightGBMModelConfig:
    target_mode: str = "log1p"
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    min_child_samples: int = 20
    random_state: int = 42
    top_k_shap: int = 8
    shap_groups: tuple[str, ...] = ("extracted", "neighbor_price", "context")
    early_stopping_rounds: int = 50


@dataclass(slots=True)
class LightGBMPriceModel:
    config: LightGBMModelConfig = field(default_factory=LightGBMModelConfig)
    feature_assembler: FeatureAssembler = field(default_factory=FeatureAssembler)
    model: LGBMRegressor | None = None
    confidence_artifacts: ConfidenceArtifacts | None = None

    def fit(
        self,
        train_examples: Iterable[PricingTrainingExample],
        *,
        validation_examples: Iterable[PricingTrainingExample] | None = None,
    ) -> LightGBMPriceModel:
        train_rows = list(train_examples)
        if not train_rows:
            raise ValueError("train_examples must not be empty.")
        train_inputs = [row.features for row in train_rows]
        train_targets = np.asarray([row.target_price for row in train_rows], dtype=float)
        train_matrix = self.feature_assembler.fit(train_inputs)

        validation_rows = list(validation_examples) if validation_examples is not None else []
        validation_matrix = None
        validation_targets = None
        validation_options = {}
        if validation_rows:
            validation_inputs = [row.features for row in validation_rows]
            validation_targets = np.asarray(
                [row.target_price for row in validation_rows], dtype=float
            )
            validation_matrix = self.feature_assembler.transform(validation_inputs)
            validation_options = {
                "eval_X": validation_matrix,
                "eval_y": self._encode_target(validation_targets),
                "eval_metric": "l2",
                "callbacks": [lgb.early_stopping(self.config.early_stopping_rounds, verbose=False)],
            }

        self.model = LGBMRegressor(
            objective="regression",
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            num_leaves=self.config.num_leaves,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            min_child_samples=self.config.min_child_samples,
            random_state=self.config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(train_matrix, self._encode_target(train_targets), **validation_options)

        if validation_matrix is not None and validation_targets is not None:
            validation_predictions = self._decode_target(self.model.predict(validation_matrix))
            self.confidence_artifacts = ConfidenceArtifacts.fit(
                validation_targets, validation_predictions
            )
        else:
            train_predictions = self._decode_target(self.model.predict(train_matrix))
            self.confidence_artifacts = ConfidenceArtifacts.fit(train_targets, train_predictions)
        return self

    def predict(self, inputs: Iterable[ModelFeatureInput]) -> list[ModelPrediction]:
        normalized_inputs = list(inputs)
        if not normalized_inputs:
            return []
        model = self._require_model()
        matrix = self.feature_assembler.transform(normalized_inputs)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            raw_predictions = model.predict(matrix)
            raw_shap = model.predict(matrix, pred_contrib=True)
        predictions = self._decode_target(raw_predictions)
        if sparse.issparse(raw_shap):
            shap_matrix = raw_shap.toarray().astype(np.float32)
        else:
            shap_matrix = np.asarray(raw_shap, dtype=np.float32)
        feature_names = self.feature_assembler.feature_names
        if shap_matrix.shape[1] == len(feature_names) + 1:
            shap_matrix = shap_matrix[:, :-1]

        outputs: list[ModelPrediction] = []
        for row_index, (model_input, prediction) in enumerate(
            zip(normalized_inputs, predictions, strict=True)
        ):
            confidence = compute_prediction_confidence(
                model_input=model_input,
                predicted_price=float(prediction),
                artifacts=self.confidence_artifacts,
            )
            shap_values = self._top_shap_values(
                model_input=model_input,
                shap_vector=shap_matrix[row_index],
                feature_names=feature_names,
            )
            outputs.append(
                ModelPrediction(
                    item_id=model_input.item_id,
                    predicted_price=round(float(prediction), 2),
                    confidence=confidence,
                    shap_values=shap_values,
                )
            )
        return outputs

    def _top_shap_values(
        self,
        *,
        model_input: ModelFeatureInput,
        shap_vector: np.ndarray,
        feature_names: list[str],
    ) -> list[ShapValue]:
        rows: list[ShapValue] = []
        for column, shap_value in zip(feature_names, shap_vector.tolist(), strict=True):
            if column.split("::", 1)[0] not in self.config.shap_groups or not shap_value:
                continue
            described = describe_feature(model_input, column)
            if described is None:
                continue
            name, value, display_name = described
            rows.append(ShapValue(name, value, round(float(shap_value), 4), display_name))
        rows.sort(key=lambda row: abs(row.shap_value), reverse=True)
        return rows[: self.config.top_k_shap]

    def _encode_target(self, values: np.ndarray) -> np.ndarray:
        if self.config.target_mode == "log1p":
            return _log1p(values)
        if self.config.target_mode == "price":
            return np.asarray(values, dtype=float)
        raise ValueError(f"Unsupported target_mode: {self.config.target_mode}")

    def _decode_target(self, values: np.ndarray) -> np.ndarray:
        if self.config.target_mode == "log1p":
            return _exp1m(values)
        if self.config.target_mode == "price":
            return np.clip(np.asarray(values, dtype=float), 1.0, None)
        raise ValueError(f"Unsupported target_mode: {self.config.target_mode}")

    def _require_model(self) -> LGBMRegressor:
        if self.model is None:
            raise RuntimeError("Model is not fit yet.")
        return self.model
