"""Severity and confidence of one signal."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import AdviceSeverity

SEVERITY_THRESHOLDS = (
    (0.8, AdviceSeverity.HIGH),
    (0.55, AdviceSeverity.MEDIUM),
    (0.25, AdviceSeverity.LOW),
)
BASE_CONFIDENCE = 0.35
SIGNAL_WEIGHT = 0.4
EVIDENCE_WEIGHT = 0.08
MAX_EVIDENCE_POINTS = 5
MAX_CONFIDENCE = 0.95


@dataclass(slots=True)
class SeverityAssessment:
    severity: AdviceSeverity
    confidence: float


def assess_signal(signal_strength: float, evidence_points: int) -> SeverityAssessment:
    strength = max(0.0, min(1.0, signal_strength))
    severity = next(
        (level for threshold, level in SEVERITY_THRESHOLDS if strength >= threshold),
        AdviceSeverity.INFO,
    )
    evidence = max(0, min(evidence_points, MAX_EVIDENCE_POINTS))
    confidence = BASE_CONFIDENCE + strength * SIGNAL_WEIGHT + evidence * EVIDENCE_WEIGHT
    return SeverityAssessment(severity, round(min(MAX_CONFIDENCE, confidence), 4))
