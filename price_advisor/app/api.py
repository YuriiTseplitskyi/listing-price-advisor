"""HTTP routes. Both workflows share one catalogue and one process."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from price_advisor.demo.build import DemoApp
from price_advisor.demo.samples import ADVISOR_SAMPLES, GENERATOR_SAMPLES
from price_advisor.generator import PricingRequest

UI_DIR = Path(__file__).resolve().parent / "ui"
COHORT_ROWS = 6


class GeneratorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    listing_id: str = ""
    title: str = Field(default="", max_length=300)
    description: str = Field(default="", max_length=5000)
    category: str = ""
    force_predict: bool = False


class AdvisorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    listing_id: str = Field(min_length=1)


def _cohort_rows(frame: Any) -> list[dict[str, Any]]:
    columns = ["listing_id", "title", "status", "price", "similarity"]
    return frame[columns].head(COHORT_ROWS).to_dict(orient="records")


def build_app(demo: DemoApp) -> FastAPI:
    app = FastAPI(title="Listing price advisor")
    app.mount("/assets", StaticFiles(directory=UI_DIR), name="assets")
    catalogue = demo.generator.catalogue

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "data": "made-up listings",
            "listings": len(catalogue),
            "llm": "off" if demo.generator.reasoner is None else "on",
            "categories": sorted({item.category for item in catalogue.listings}),
            "generator_samples": GENERATOR_SAMPLES,
            "advisor_samples": ADVISOR_SAMPLES,
        }

    @app.post("/api/price-generator")
    def generate(payload: GeneratorPayload) -> dict[str, Any]:
        try:
            result = demo.generator.run(PricingRequest(**payload.model_dump()))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"price": result.price, **asdict(result)}

    @app.post("/api/pricing-advisor")
    def advise(payload: AdvisorPayload) -> dict[str, Any]:
        try:
            result = demo.advisor.run(payload.listing_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "title": result.listing.title,
            "currency": "UAH",
            "diagnostic": asdict(result.diagnostic),
            "explanation": asdict(result.explanation),
            "sold": _cohort_rows(result.cohorts.sold),
            "active": _cohort_rows(result.cohorts.active),
        }

    return app
