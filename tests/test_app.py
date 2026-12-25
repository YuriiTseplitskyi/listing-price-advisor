import numpy as np
import pytest
from fastapi.testclient import TestClient

from price_advisor.app.api import build_app
from price_advisor.demo.catalogue import make_listings
from price_advisor.generator import build_training_examples
from price_advisor.retrieval import Catalogue


@pytest.fixture(scope="module")
def client(demo):
    return TestClient(build_app(demo))


def test_page_and_assets_are_served_without_remote_files(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "http" not in page.text
    for name in ("app.js", "styles.css"):
        assert client.get(f"/assets/{name}").status_code == 200


def test_info_says_the_data_is_made_up(client):
    info = client.get("/api/info").json()
    assert (info["data"], info["llm"]) == ("made-up listings", "off")


def test_every_generator_sample_works(client):
    samples = client.get("/api/info").json()["generator_samples"]
    answers = []
    for sample in samples:
        payload = {"title": sample["title"], "description": sample["description"]}
        response = client.post("/api/price-generator", json=payload)
        assert response.status_code == 200
        answers.append(response.json()["stop_stage"])
    assert answers == ["", "retrieval"]


@pytest.mark.parametrize(
    ("listing_id", "direction"),
    [
        ("demo-lower", "consider_lowering"),
        ("demo-raise", "consider_raising"),
        ("demo-keep", "keep"),
    ],
)
def test_every_advisor_sample_works(client, listing_id, direction):
    body = client.post("/api/pricing-advisor", json={"listing_id": listing_id}).json()
    assert body["diagnostic"]["direction_hint"] == direction
    assert body["explanation"]["reasons"]
    assert 0 < len(body["sold"]) <= 6


@pytest.mark.parametrize(
    ("path", "payload", "status"),
    [
        ("price-generator", {}, 422),
        ("price-generator", {"title": "x" * 301}, 422),
        ("price-generator", {"title": "лампа", "unknown": 1}, 422),
        ("price-generator", {"listing_id": "missing"}, 404),
        ("pricing-advisor", {"listing_id": ""}, 422),
        ("pricing-advisor", {"listing_id": "missing"}, 404),
    ],
)
def test_bad_requests_get_a_clear_status(client, path, payload, status):
    assert client.post(f"/api/{path}", json=payload).status_code == status


def test_made_up_catalogue_is_reproducible():
    listings = make_listings(200)
    assert listings == make_listings(200)
    assert listings != make_listings(200, seed=1)
    assert all(item.listing_id.startswith("demo-") and item.price > 0 for item in listings)


def test_demo_model_follows_the_price_of_unseen_listings(demo):
    catalogue = demo.generator.catalogue
    split = int(len(catalogue) * 0.9)
    older, newest = catalogue.listings[:split], catalogue.listings[split:]
    vectors = np.stack([item.text_embedding for item in catalogue.items])
    examples = build_training_examples(Catalogue(older, vectors[:split]), newest, vectors[split:])
    predicted = [
        p.predicted_price for p in demo.generator.model.predict(e.features for e in examples)
    ]
    prices = [item.price for item in newest]
    assert np.corrcoef(np.log(predicted), np.log(prices))[0, 1] > 0.9
