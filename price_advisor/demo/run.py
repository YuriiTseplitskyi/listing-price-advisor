"""Both workflows in the terminal."""

from __future__ import annotations

from price_advisor.generator import PricingRequest

from .build import build_demo
from .samples import ADVISOR_SAMPLES, GENERATOR_SAMPLES


def run_demo() -> None:
    app = build_demo()
    print("All listings, brands and prices below are made up.")
    print(f"Catalogue: {len(app.generator.catalogue)} listings\n")

    print("Price generator")
    for sample in GENERATOR_SAMPLES:
        result = app.generator.run(
            PricingRequest(title=sample["title"], description=sample["description"])
        )
        print(f"  {sample['title']}")
        if result.price is None:
            print(f"    no price, stopped at: {result.stop_stage}")
            print(f"    {result.decision_explanation.detailed_explanation_uk}")
        else:
            confidence = result.model_prediction.confidence
            print(
                f"    {result.price:,.0f} UAH, interval {confidence.interval_low:,.0f}"
                f"-{confidence.interval_high:,.0f}, confidence {confidence.label}"
            )
        for warning in result.warnings:
            print(f"    {warning}")

    print("\nPricing advisor")
    for sample in ADVISOR_SAMPLES:
        result = app.advisor.run(sample["listing_id"])
        diagnostic = result.diagnostic
        print(
            f"  {result.listing.title}, now {result.listing.price:,.0f} UAH:"
            f" {diagnostic.direction_hint}"
        )
        print(f"    {result.explanation.summary}")
