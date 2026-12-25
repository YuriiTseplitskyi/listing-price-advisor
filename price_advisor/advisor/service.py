"""The advisor workflow for one active listing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from price_advisor.retrieval import Catalogue, Listing

from .explanation import build_explanation
from .market import ListingCohorts, build_listing_cohorts, build_market_state
from .rules import RepricingAdvisor
from .schemas import RepricingDiagnostic, RepricingExplanation


@dataclass(slots=True)
class AdvisorResult:
    listing: Listing
    cohorts: ListingCohorts
    diagnostic: RepricingDiagnostic
    explanation: RepricingExplanation


class PricingAdvisor:
    def __init__(
        self,
        catalogue: Catalogue,
        *,
        rules: RepricingAdvisor | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.catalogue = catalogue
        self.rules = rules or RepricingAdvisor()
        self.clock = clock

    def run(self, listing_id: str) -> AdvisorResult:
        listing = self.catalogue.get(listing_id)
        if listing.status != "ACTIVE":
            raise ValueError(f"Listing is not active: {listing_id}")
        cohorts = build_listing_cohorts(self.catalogue, listing_id)
        diagnostic = self.rules.evaluate(build_market_state(cohorts, self.clock()))
        return AdvisorResult(listing, cohorts, diagnostic, build_explanation(diagnostic))
