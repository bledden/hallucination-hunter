"""Core data models for Hallucination Hunter."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ClaimType(str, Enum):
    """Classification of claim types in LLM output."""

    FACTUAL = "factual"
    TEMPORAL = "temporal"
    NUMERICAL = "numerical"
    ATTRIBUTION = "attribution"
    DEFINITION = "definition"
    CAUSAL = "causal"
    COMPARATIVE = "comparative"
    UNKNOWN = "unknown"


class HallucinationVerdict(str, Enum):
    """Final verdict on whether a span is hallucinated."""

    HALLUCINATED = "hallucinated"
    SUPPORTED = "supported"
    UNCERTAIN = "uncertain"


class ClaimSpan(BaseModel):
    """A specific claim extracted from the answer text."""

    text: str
    start_idx: int
    end_idx: int
    claim_type: ClaimType = ClaimType.UNKNOWN


class DetectionSignal(BaseModel):
    """A signal from one detection layer about a claim."""

    layer: str  # "consistency", "pattern", "web_verification"
    claim: ClaimSpan
    is_hallucinated: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class AnalysisRequest(BaseModel):
    """Input to the hallucination detection pipeline."""

    id: UUID = Field(default_factory=uuid4)
    context: str
    question: str
    answer: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AnalysisResponse(BaseModel):
    """Output from the hallucination detection pipeline."""

    request_id: UUID
    claims: list[ClaimSpan]
    signals: list[DetectionSignal]
    verdict: HallucinationVerdict
    overall_confidence: float = Field(ge=0.0, le=1.0)
    hallucinated_spans: list[ClaimSpan] = Field(default_factory=list)
    reasoning: str = ""
    detection_time_ms: float = 0.0


class FeedbackRequest(BaseModel):
    """Ground truth feedback for a previous analysis."""

    request_id: UUID
    hallucinated_spans: list[ClaimSpan] = Field(default_factory=list)
    is_hallucinated: bool
    notes: str = ""


class FeedbackResponse(BaseModel):
    """Response after processing feedback and updating strategies."""

    request_id: UUID
    patterns_updated: int = 0
    patterns_created: int = 0
    strategies_adjusted: int = 0
    new_accuracy: float | None = None


class Pattern(BaseModel):
    """A learned hallucination detection pattern."""

    id: UUID = Field(default_factory=uuid4)
    description: str
    claim_type: ClaimType
    condition: str  # Natural language description of when this pattern fires
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    times_seen: int = 0
    times_correct: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def update_accuracy(self, was_correct: bool) -> None:
        self.times_seen += 1
        if was_correct:
            self.times_correct += 1
        self.confidence = self.times_correct / self.times_seen if self.times_seen > 0 else 0.5
        self.updated_at = datetime.now(timezone.utc)


class ErrorMemory(BaseModel):
    """A stored memory of a past detection error, used for self-correction."""

    id: UUID = Field(default_factory=uuid4)
    claim_text: str
    claim_type: ClaimType
    was_hallucinated: bool  # ground truth
    original_prediction: bool  # what the system originally predicted
    context_summary: str  # brief context fingerprint
    correction_confidence: float = Field(ge=0.0, le=1.0, default=0.9)
    times_applied: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StrategyMetrics(BaseModel):
    """Tracking metrics for a detection strategy over time."""

    strategy_name: str
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    total_evaluations: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
