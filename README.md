# Listing price advisor

Suggests a price for a second-hand marketplace listing. It looks up similar listings, predicts a price with LightGBM, and **refuses to answer when the evidence is weak**. A second tool tells the owner of an active listing to keep, lower or raise the price.

Built by a team of three for the final of the SKELAR x mono AI Competition 2026, top 10. The real listings, embeddings and trained model are not in this repository. The demo runs on made-up listings, so **its prices mean nothing**.

![The web app with a price for a made-up smartphone](docs/app.png)

## How it works

```mermaid
flowchart LR
    draft["Title and<br/>description"] --> bm25["BM25 finds<br/>similar wording"]
    bm25 --> search["Vector search<br/>12 neighbours"]
    search --> gate1{"Enough listings,<br/>prices agree?"}
    gate1 -- yes --> model["LightGBM<br/>price, range, SHAP"]
    model --> gate2{"Confident, close<br/>to the median?"}
    gate2 -- yes --> price["Price"]
    price -.-> llm["Optional LLM<br/>explanation"]
    gate1 -- no --> stop["No price,<br/>with the reason"]
    gate2 -- no --> stop
```

- **Query vector without an embedding model.** BM25 picks the 8 listings with the closest wording. The mean of their stored vectors, weighted by the BM25 score, becomes the query vector.
- **First gate.** With 12 neighbours it needs 3 to 5 of them inside a window of 1 to 6 months. The ratio of the highest to the lowest price must stay under a limit between 1.5 and 6.5, set by the category.
- **Model.** LightGBM on log price. Features: neighbour prices, the query and neighbour vectors, BM25 scores, and fields read from the text such as storage, battery and condition.
- **Second gate.** The confidence score must be at least 0.55, and the price must stay near the median of the neighbours.
- **Advisor.** Rules, no model. It compares the listing with 20 sold and 20 active neighbours of its category. Rising sale prices suggest raising, a listing that stays too long suggests lowering, otherwise keep. The suggested price is always a price seen in the market or the present price plus the recent change.

The page is in English, the text for sellers is in Ukrainian.

## Structure

```
price_advisor/
  retrieval/     vector search, BM25, the catalogue
  confidence/    the two gates and their adaptive thresholds
  model/         feature matrix, LightGBM, confidence score
  generator/     the price generator: retrieval, gates, model, explanation
  advisor/       market signals and repricing rules
  llm/           prompt, JSON schema, client; off by default
  app/           FastAPI routes and the page
  demo/          made-up catalogue, demo training, terminal demo
results/         status counts of the real listings, totals only
tests/           offline tests
```

## Run

Python 3.12. No key and no GPU needed.

```bash
git clone https://github.com/YuriiTseplitskyi/listing-price-advisor.git
cd listing-price-advisor
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Both tools in the terminal:

```bash
python -m price_advisor demo
```

It generates 1,203 made-up listings, trains a small model in a few seconds and prints a price, a refusal and three pieces of advice. The last digits can differ between machines.

The web app, on http://localhost:8000:

```bash
python -m price_advisor serve
```

The LLM explanation is off. Without it the app shows the price of the model and says that the explanation step ran in dry-run mode. To turn it on, set `PRICE_ADVISOR_LLM=1` and `OPENAI_API_KEY` before `serve`. The text of the request and of up to 10 similar listings then goes to the API, and each price is a paid call.

## Test

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest
```

## Data

The organisers gave the listings to the participants. They are not here, and neither are the embeddings and the models made from them. The brands, titles, prices and dates in the demo come from the seeded generator in `price_advisor/demo/catalogue.py`. No real listing was used to make them.

## My part

23 of the 29 commits in the team repository are mine, counted over all branches.

| Who | Part |
|---|---|
| Me | Retrieval, the confidence gates, the serving model and its features, the LLM step, the price generator, the advisor rules, the first version of the page, the retrieval and embedding experiments |
| Teammate | The field parser and the first LightGBM baseline, which the later models build on |
| Teammate | The advisor flow in the page, interface polish, packaging and documentation of the event app |

## Limits

- The real listings, the embeddings, the trained model and the experiment scripts are not included. The code here was run only on made-up listings.
- In the real data the price is mostly the last asking price of a deleted listing, not a confirmed sale. Of 59,790 rows, 11,398 were sold ([counts](results/listing_status_counts.csv)).
- The gates and the advice were not measured: how often a refusal is right is unknown.
- The price range uses one error value for all items, so it is too wide for cheap ones.
- When the LLM is on, it returns the final price, and nothing in the code limits how far it moves from the model. This version was tested with a stand-in for the API, not with a live call.
- The code was cleaned up after the event:
  - The page and the HTTP layer were rewritten and are smaller.
  - The advisor now counts only listings with the status "sold". The event version counted every listing that was not active.
  - TF-IDF with SVD replaces the sentence embeddings. The search supports image vectors, but the demo has none.
  - A title that shares no word with the catalogue now gets an error. The event version fell back to fuzzy matching.
  - The event app also had a model that extracts attributes from the text. It is left out, and regular expressions remain.

## License

No licence is granted yet: this is team work, and all authors have to agree on one.
