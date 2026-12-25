import numpy as np
import pytest

from price_advisor.retrieval import (
    BM25Index,
    RetrievalQuery,
    SearchConfig,
    SearchItem,
    VectorSearchEngine,
)

TEXT = SearchConfig(top_k=2, retrieval_space="text")


def vector(*values):
    return np.asarray(values, dtype=np.float32)


@pytest.fixture
def engine():
    return VectorSearchEngine(
        [
            SearchItem("a", 100, vector(1, 0), vector(0, 1)),
            SearchItem("b", 200, vector(1, 1), vector(0, 1)),
            SearchItem("c", 900, vector(0, 1), vector(1, 0)),
        ]
    )


def test_neighbours_are_ordered_and_priced(engine):
    result = engine.search(RetrievalQuery(text_embedding=vector(2, 0)), TEXT)
    assert [hit.listing_id for hit in result.neighbors] == ["a", "b"]
    assert result.neighbors[0].similarity == pytest.approx(1.0, abs=1e-6)
    assert result.price_summary.neighbor_count == 2
    assert result.price_summary.median == 150
    # The mean is weighted by distance, so the exact match dominates.
    assert result.price_summary.weighted_mean == pytest.approx(100, abs=1)


def test_a_listing_is_never_its_own_neighbour(engine):
    result = engine.search(RetrievalQuery("a", vector(1, 0)), TEXT)
    assert [hit.listing_id for hit in result.neighbors] == ["b", "c"]


def test_minimum_similarity_can_leave_nothing(engine):
    config = SearchConfig(top_k=3, retrieval_space="text", min_similarity=0.5)
    assert engine.search(RetrievalQuery(text_embedding=vector(-1, 0)), config).neighbors == []


def test_combined_space_needs_both_vectors(engine):
    with pytest.raises(ValueError, match="image_embedding"):
        engine.search(RetrievalQuery(text_embedding=vector(1, 0)), SearchConfig(top_k=2))


def test_combined_space_uses_the_image(engine):
    query = RetrievalQuery(text_embedding=vector(1, 1), image_embedding=vector(1, 0))
    config = SearchConfig(top_k=1, text_weight=0.2, image_weight=0.8)
    assert engine.search(query, config).neighbors[0].listing_id == "c"


def test_bm25_ranks_shared_rare_words_first():
    index = BM25Index.from_texts(["red desk lamp", "red desk", "red chair"])
    scores = index.score("lamp red")
    assert int(np.argmax(scores)) == 0
    assert np.all(index.score("piano") == 0)
