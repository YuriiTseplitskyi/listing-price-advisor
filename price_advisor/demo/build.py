"""Embeds the made-up catalogue, trains the demo model and wires both workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from price_advisor.advisor import PricingAdvisor
from price_advisor.generator import PriceGenerator, build_training_examples
from price_advisor.llm import PricingReasoner, llm_enabled
from price_advisor.model import LightGBMModelConfig, LightGBMPriceModel
from price_advisor.retrieval import Catalogue

from .catalogue import DEMO_NOW, DEMO_SEED, make_listings

EMBEDDING_DIM = 32


@dataclass(slots=True)
class DemoApp:
    generator: PriceGenerator
    advisor: PricingAdvisor


def build_demo(count: int = 1200, seed: int = DEMO_SEED) -> DemoApp:
    """Train on the oldest 80 %, tune on the next 10 %; the newest listings stay out of training."""
    listings = make_listings(count, seed)
    train_end, validation_end = int(len(listings) * 0.8), int(len(listings) * 0.9)
    train = listings[:train_end]
    validation = listings[train_end:validation_end]

    # TF-IDF + SVD stands in for the sentence embeddings of the real system.
    embedder = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
        TruncatedSVD(EMBEDDING_DIM, random_state=seed),
        Normalizer(copy=False),
    )
    embedder.fit([item.text for item in train])
    embeddings = embedder.transform([item.text for item in listings]).astype(np.float32)

    train_catalogue = Catalogue(train, embeddings[:train_end])
    model = LightGBMPriceModel(LightGBMModelConfig(random_state=seed)).fit(
        build_training_examples(train_catalogue, train, embeddings[:train_end]),
        validation_examples=build_training_examples(
            train_catalogue, validation, embeddings[train_end:validation_end]
        ),
    )

    catalogue = Catalogue(listings, embeddings)
    return DemoApp(
        generator=PriceGenerator(
            catalogue,
            model,
            reasoner=PricingReasoner() if llm_enabled() else None,
            clock=lambda: DEMO_NOW,
        ),
        advisor=PricingAdvisor(catalogue, clock=lambda: DEMO_NOW),
    )
