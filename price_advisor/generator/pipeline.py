"""Retrieval, confidence gates, price model and the optional explanation, in that order."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime

import numpy as np

from price_advisor.confidence import (
    ModelConfidenceInput,
    RetrievalConfidenceInput,
    evaluate_model_confidence,
    evaluate_retrieval_confidence,
)
from price_advisor.llm import (
    Comparable,
    FeatureImpact,
    LLMError,
    PricingLLMInput,
    PricingReasoner,
)
from price_advisor.model import (
    LightGBMPriceModel,
    ModelFeatureInput,
    ModelPrediction,
    PricingTrainingExample,
    build_model_feature_input,
)
from price_advisor.retrieval import (
    Catalogue,
    Listing,
    RetrievalQuery,
    RetrievalResult,
    SearchConfig,
)

from .contracts import ComparableListing, PricingRequest, PricingResult
from .listing_features import build_bm25_feature_block, extract_listing_features
from .stop_explanation import build_model_stop_explanation, build_retrieval_stop_explanation

LEXICAL_BOOTSTRAP_TOP_K = 8
MAX_LLM_COMPARABLES = 10
DRY_RUN_WARNING = (
    "The LLM is off, so the explanation step ran in dry-run mode: "
    "the price comes from the model, no text was written."
)


def bootstrap_text_embedding(catalogue: Catalogue, title: str, description: str) -> np.ndarray:
    """Place a new listing in the embedding space without running an embedding model.

    BM25 finds the listings with the closest wording; the query vector is the mean of their
    embeddings, weighted by the BM25 score.
    """
    scores = 0.72 * catalogue.title_bm25.score(title)
    scores = scores + 0.28 * catalogue.description_bm25.score(description or title)
    ranked = [index for index in np.argsort(scores)[::-1] if scores[index] > 0]
    ranked = ranked[:LEXICAL_BOOTSTRAP_TOP_K]
    if ranked:
        combined = np.average(catalogue.engine.text_matrix[ranked], axis=0, weights=scores[ranked])
        norm = float(np.linalg.norm(combined))
        if norm > 1e-12:
            return (combined / norm).astype(np.float32)
    raise ValueError("No listing in the catalogue shares a word with this text. Add more details.")


def resolve_retrieval_space(text: np.ndarray | None, image: np.ndarray | None) -> str:
    if text is not None and image is not None:
        return "weighted_sum" if text.size == image.size else "concat"
    return "image" if text is None else "text"


def search_comparables(
    catalogue: Catalogue,
    *,
    listing_id: str,
    text_embedding: np.ndarray | None,
    image_embedding: np.ndarray | None,
    top_k: int,
) -> RetrievalResult:
    return catalogue.engine.search(
        RetrievalQuery(listing_id, text_embedding, image_embedding),
        SearchConfig(
            top_k=top_k, retrieval_space=resolve_retrieval_space(text_embedding, image_embedding)
        ),
    )


def build_features(
    catalogue: Catalogue,
    retrieval: RetrievalResult,
    *,
    item_id: str,
    title: str,
    description: str,
    category: str,
) -> ModelFeatureInput:
    """The model input. Training and serving both go through this function."""
    names, values = build_bm25_feature_block(
        title=title,
        description=description,
        retrieved_indices=[catalogue.index_by_id[hit.listing_id] for hit in retrieval.neighbors],
        title_index=catalogue.title_bm25,
        description_index=catalogue.description_bm25,
    )
    extracted, display_names = extract_listing_features(title=title, description=description)
    return build_model_feature_input(
        retrieval_result=retrieval,
        bm25_feature_names=names,
        bm25_feature_values=values,
        item_id=item_id,
        extracted_features=extracted,
        feature_display_names=display_names,
        context_features={
            "category": category,
            "brand": catalogue.majority(retrieval, "brand"),
            "has_description": 1 if description.strip() else 0,
        },
    )


def build_training_examples(
    catalogue: Catalogue,
    listings: Iterable[Listing],
    text_embeddings: np.ndarray,
    *,
    top_k: int = 12,
) -> list[PricingTrainingExample]:
    """Features of each listing against `catalogue`; a listing is never its own neighbour."""
    examples = []
    for listing, embedding in zip(listings, text_embeddings, strict=True):
        retrieval = search_comparables(
            catalogue,
            listing_id=listing.listing_id,
            text_embedding=embedding,
            image_embedding=None,
            top_k=top_k,
        )
        features = build_features(
            catalogue,
            retrieval,
            item_id=listing.listing_id,
            title=listing.title,
            description=listing.description,
            category=listing.category,
        )
        examples.append(PricingTrainingExample(features=features, target_price=listing.price))
    return examples


class PriceGenerator:
    def __init__(
        self,
        catalogue: Catalogue,
        model: LightGBMPriceModel,
        *,
        reasoner: PricingReasoner | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.catalogue = catalogue
        self.model = model
        self.reasoner = reasoner
        self.clock = clock

    def run(self, request: PricingRequest) -> PricingResult:
        title, description, category = request.title.strip(), request.description.strip(), ""
        created_at = self.clock()
        if request.listing_id:
            listing = self.catalogue.get(request.listing_id)
            title = title or listing.title
            description = description or listing.description
            category = listing.category
            created_at = listing.created_at
            text_embedding, image_embedding = self.catalogue.embeddings_of(listing.listing_id)
        elif title:
            text_embedding = bootstrap_text_embedding(self.catalogue, title, description)
            image_embedding = None
        else:
            raise ValueError("Provide a title or a listing id.")

        retrieval = search_comparables(
            self.catalogue,
            listing_id=request.listing_id,
            text_embedding=text_embedding,
            image_embedding=image_embedding,
            top_k=request.top_k,
        )
        evidence = self.catalogue.evidence(retrieval)
        category = request.category or category or self.catalogue.majority(retrieval, "category")
        profile = self.catalogue.category_profile(category, created_at)
        retrieval_confidence = evaluate_retrieval_confidence(
            RetrievalConfidenceInput(
                query_created_at=created_at,
                similar_products=evidence,
                category_price_profile=profile,
            )
        )
        result = PricingResult(
            title=title,
            category=category,
            currency=request.currency,
            scenario="predicted",
            stop_stage="",
            retrieval_space=retrieval.retrieval_space,
            comparables=self._comparables(retrieval),
            price_summary=retrieval.price_summary,
            retrieval_confidence=retrieval_confidence,
        )
        if not retrieval_confidence.passed:
            if not request.force_predict:
                result.scenario = "refused"
                result.stop_stage = "retrieval"
                result.decision_explanation = build_retrieval_stop_explanation(retrieval_confidence)
                return result
            result.scenario = "forced"
            result.warnings.append("The comparables failed the confidence rules; price was forced.")

        prediction = self.model.predict(
            [
                build_features(
                    self.catalogue,
                    retrieval,
                    item_id=request.listing_id or "query",
                    title=title,
                    description=description,
                    category=category,
                )
            ]
        )[0]
        model_confidence = evaluate_model_confidence(
            ModelConfidenceInput(
                predicted_price=prediction.predicted_price,
                model_confidence_score=prediction.confidence.score,
                model_confidence_threshold=request.model_confidence_threshold,
                query_created_at=created_at,
                similar_products=evidence,
                category_price_profile=profile,
                selected_window_months=retrieval_confidence.adaptive_window_months,
            )
        )
        result.model_prediction = prediction
        result.model_confidence = model_confidence
        if not model_confidence.passed:
            if not request.force_predict:
                result.scenario = "refused"
                result.stop_stage = "model"
                result.decision_explanation = build_model_stop_explanation(model_confidence)
                return result
            result.scenario = "forced"
            result.warnings.append("The prediction failed the confidence rules; price was forced.")

        self._explain(result, description, prediction)
        return result

    def _comparables(self, retrieval: RetrievalResult) -> list[ComparableListing]:
        rows = []
        for hit in retrieval.neighbors:
            listing = self.catalogue.get(hit.listing_id)
            rows.append(
                ComparableListing(
                    listing_id=listing.listing_id,
                    title=listing.title,
                    description=listing.description,
                    price=listing.price,
                    status=listing.status,
                    similarity=hit.similarity,
                    distance=hit.distance,
                )
            )
        return rows

    def _explain(
        self, result: PricingResult, description: str, prediction: ModelPrediction
    ) -> None:
        if self.reasoner is None:
            result.llm_mode = "dry_run"
            result.warnings.append(DRY_RUN_WARNING)
            return
        request = PricingLLMInput(
            target_title=result.title,
            target_description=description,
            category_hint=result.category,
            currency=result.currency,
            model_price=prediction.predicted_price,
            comparables=[
                Comparable(item.title, item.description, item.price)
                for item in result.comparables[:MAX_LLM_COMPARABLES]
            ],
            feature_impacts=[
                FeatureImpact(
                    item.feature_name, item.shap_value, item.feature_value, item.display_name
                )
                for item in prediction.shap_values
            ],
        )
        try:
            result.llm_output = self.reasoner.analyze(request)
            result.llm_mode = "live"
        except LLMError as exc:
            result.llm_mode = "failed"
            result.warnings.append(f"No explanation, the price comes from the model. {exc}")
