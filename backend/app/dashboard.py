"""Read cached dashboard analytics and record local recommendation decisions."""

import json
from dataclasses import asdict
from datetime import datetime
from functools import cache
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.nlp.hygiene import LANGUAGE_MODEL_FILENAME, phase2_artifacts
from backend.nlp.language import LanguageModel
from backend.nlp.pipeline import analyze_complaint, load_lab_index, phase4_artifacts

from .dashboard_audit import latest_decisions, read_activity, record_decision
from .dashboard_data import DashboardData, dashboard_data
from .dashboard_examples import complaint_examples

router = APIRouter()
Snapshot = Annotated[DashboardData, Depends(dashboard_data)]
Filter = Annotated[str | None, Query(max_length=80)]
PageSize = Annotated[int, Query(ge=1, le=100)]
PageOffset = Annotated[int, Query(ge=0, le=1_000_000)]


class ComplaintRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    location_key: str | None = Field(default=None, max_length=80)
    created_at: datetime | None = None

    @field_validator("text")
    @classmethod
    def require_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Some complaint text is required.")
        return value


class DecisionRequest(BaseModel):
    decision: Literal["accept", "modify", "reject"]
    reason: str | None = Field(default=None, max_length=1200)
    modification: str | None = Field(default=None, max_length=1200)

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def require_rejection_reason(self) -> "DecisionRequest":
        if self.decision == "reject" and not (self.reason or "").strip():
            raise ValueError("A rejection needs a reason.")
        return self


class ActivityItem(BaseModel):
    id: int
    timestamp: str
    event: str
    recommendation_id: str
    decision: Literal["accept", "modify", "reject"]
    reason: str | None = None
    modification: str | None = None


class ActivityPage(BaseModel):
    items: list[ActivityItem]
    total: int


@cache
def _language_model() -> LanguageModel | None:
    model_path = phase2_artifacts() / LANGUAGE_MODEL_FILENAME
    if not model_path.is_file():
        return None
    return LanguageModel.from_dict(json.loads(model_path.read_text(encoding="utf-8")))


@router.get("/overview", tags=["Dashboard"])
def overview(data: Snapshot) -> dict:
    """Summarize the synthetic snapshot in plain language."""
    result = data.overview()
    decided = latest_decisions()
    waiting = sum(
        bool(case["recommendations"]) and case["recommendations"][0]["id"] not in decided
        for case in data.cases
    )
    return {**result, "counts": {**result["counts"], "recommendations_awaiting": waiting}}


@router.get("/hotspots", tags=["Dashboard"])
def hotspots(data: Snapshot, district: Filter = None, service: Filter = None) -> dict:
    """List matching hotspots and their map shapes."""
    return data.hotspots(district, service)


@router.get("/hotspots/{id}", tags=["Dashboard"])
def hotspot(id: str, data: Snapshot) -> dict:
    """Show the timeline, likely causes, redacted evidence and proposed actions."""
    case = data.case_file(id)
    if case is None:
        raise HTTPException(404, "Hotspot not found.")
    decided = latest_decisions()
    statuses = {"accept": "accepted", "modify": "modified", "reject": "rejected"}
    recommendations = []
    for recommendation in case["recommendations"]:
        entry = decided.get(recommendation["id"])
        recommendations.append(
            {
                **recommendation,
                "status": statuses[entry["decision"]] if entry else "proposed",
                "decision": entry,
            }
        )
    return {
        **case,
        "example_complaints": complaint_examples(case, data.snapshot_start_date, data.source_size),
        "recommendations": recommendations,
    }


@router.get("/alerts", tags=["Dashboard"])
def alerts(data: Snapshot) -> dict:
    """Show provisional and weekly alerts with the monthly comparison."""
    return data.alerts()


@router.get("/closure-queue", tags=["Dashboard"])
def closure_queue(data: Snapshot, limit: PageSize = 25, offset: PageOffset = 0) -> dict:
    """Page through scored closures and show counts by service and place."""
    return data.closure_queue(limit, offset)


@router.get("/impact", tags=["Dashboard"])
def impact(data: Snapshot) -> dict:
    """Compare historical synthetic repeat rates with matched control wards."""
    return data.impact()


@router.get("/evaluation", tags=["Dashboard"])
def evaluation(data: Snapshot) -> dict:
    """Show measured results, denominators and evidence limitations."""
    return data.evaluation()


@router.post("/complaint-lab/analyze", tags=["Complaint Lab"])
def complaint_lab(request: ComplaintRequest, data: Snapshot) -> dict:
    """Run the local pipeline and return redacted results without storing the input."""
    try:
        index = (
            load_lab_index(phase4_artifacts() / "small") if data.source_size == "small" else None
        )
        result = analyze_complaint(
            request.text,
            model=_language_model(),
            index=index,
            location_key=request.location_key,
            created_at=request.created_at,
        )
    except ValueError as error:
        raise HTTPException(422, "Check the location and complaint timestamp.") from error
    prediction = result.taxonomy
    return {
        "language_style": result.text.language_style,
        "redacted_text": result.text.redacted_text,
        "redaction_tags": list(dict.fromkeys(span.kind for span in result.text.redaction_spans)),
        "normalized_text": result.text.normalized_text,
        "phonetic_key": result.text.phonetic_key,
        "category": prediction.label if prediction else None,
        "confidence": prediction.confidence if prediction else None,
        "cause_evidence": [asdict(cause) for cause in result.cause_evidence],
        "nearest": [asdict(neighbor) for neighbor in result.nearest],
        "suggested_link": asdict(result.suggested_link) if result.suggested_link else None,
        "history_status": result.history_status,
    }


@router.post(
    "/recommendations/{id}/decision",
    tags=["Decisions"],
    status_code=status.HTTP_201_CREATED,
    response_model=ActivityItem,
)
def decide(id: str, request: DecisionRequest, data: Snapshot) -> dict:
    """Append an accepted, modified or rejected recommendation to the audit log."""
    if id not in data.recommendation_ids:
        raise HTTPException(404, "Recommendation not found.")
    try:
        return record_decision(id, request.decision, request.reason, request.modification)
    except ValueError as error:
        raise HTTPException(422, "Provide a decision and a reason for rejection.") from error


@router.get("/activity", tags=["Decisions"], response_model=ActivityPage)
def activity(limit: PageSize = 50, offset: PageOffset = 0) -> dict:
    """Show saved decisions, most recent first."""
    return read_activity(limit=limit, offset=offset)
