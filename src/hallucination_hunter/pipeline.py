"""Main detection pipeline that orchestrates all layers."""

from __future__ import annotations

import logging
import time
from uuid import UUID

from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.detectors.consistency import ConsistencyDetector
from hallucination_hunter.detectors.error_correction import ErrorCorrectionDetector
from hallucination_hunter.detectors.pattern_detector import PatternDetector
from hallucination_hunter.detectors.verdict import VerdictEngine
from hallucination_hunter.improvement.strategy_updater import StrategyUpdater
from hallucination_hunter.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    DetectionSignal,
    FeedbackRequest,
    FeedbackResponse,
)
from hallucination_hunter.store.pattern_store import PatternStore
from hallucination_hunter.verification.web_verifier import WebVerifier

logger = logging.getLogger(__name__)


class HallucinationPipeline:
    """Orchestrates the full hallucination detection pipeline."""

    def __init__(
        self,
        store: PatternStore,
        client: AsyncOpenAI | None = None,
        enable_web_verification: bool = True,
    ):
        self._store = store
        self._client = client or create_client()

        self._consistency = ConsistencyDetector(client=self._client)
        self._pattern = PatternDetector(store=store, client=self._client)
        self._error_correction = ErrorCorrectionDetector(store=store, client=self._client)
        self._verdict = VerdictEngine()
        self._web_verifier = WebVerifier(client=self._client)
        self._updater = StrategyUpdater(store=store, client=self._client)
        self._enable_web = enable_web_verification

    async def analyze(self, request: AnalysisRequest) -> AnalysisResponse:
        """Run the full detection pipeline on an input triple."""
        t0 = time.perf_counter()
        all_signals: list[DetectionSignal] = []

        # Dynamic weight adjustment: use strategy metrics from past feedback
        all_metrics = await self._store.get_all_metrics()
        if all_metrics:
            self._verdict.update_weights_from_metrics(all_metrics)

        # Layer 1: Consistency Detection — extract claims and check against context
        claims, consistency_signals = await self._consistency.detect(request)
        all_signals.extend(consistency_signals)
        logger.info(
            "Layer 1 (consistency): %d claims, %d signals",
            len(claims),
            len(consistency_signals),
        )

        # Layer 3: Pattern-Based Detection — match claims against learned patterns
        pattern_signals = await self._pattern.detect(claims, request.context)
        all_signals.extend(pattern_signals)
        logger.info("Layer 3 (patterns): %d signals", len(pattern_signals))

        # Layer 4: Error Correction — apply learned corrections from past mistakes
        correction_signals = await self._error_correction.detect(claims, request.context)
        all_signals.extend(correction_signals)
        logger.info("Layer 4 (error correction): %d signals", len(correction_signals))

        # Layer 2: Web Verification — only for flagged claims (expensive)
        if self._enable_web:
            web_signals = await self._web_verifier.verify_claims(claims, all_signals)
            all_signals.extend(web_signals)
            logger.info("Layer 2 (web): %d signals", len(web_signals))

        # Verdict: Aggregate all signals
        verdict, confidence, hallucinated_spans, reasoning = self._verdict.aggregate(
            claims, all_signals
        )

        elapsed = (time.perf_counter() - t0) * 1000

        response = AnalysisResponse(
            request_id=request.id,
            claims=claims,
            signals=all_signals,
            verdict=verdict,
            overall_confidence=confidence,
            hallucinated_spans=hallucinated_spans,
            reasoning=reasoning,
            detection_time_ms=elapsed,
        )

        # Store analysis for later feedback
        await self._store.save_analysis(
            request.id,
            {
                "request": request.model_dump(),
                "response": response.model_dump(),
            },
        )

        logger.info(
            "Analysis complete: verdict=%s, confidence=%.2f, time=%.0fms",
            verdict.value,
            confidence,
            elapsed,
        )
        return response

    async def process_feedback(self, feedback: FeedbackRequest) -> FeedbackResponse:
        """Process ground truth feedback and trigger self-improvement."""
        # Retrieve the original analysis
        analysis_data = await self._store.get_analysis(feedback.request_id)
        if not analysis_data:
            raise ValueError(f"No analysis found for request {feedback.request_id}")

        # Reconstruct the signals from stored data
        response_data = analysis_data.get("response", {})
        signals = [
            DetectionSignal.model_validate(s)
            for s in response_data.get("signals", [])
        ]

        # Store error memories for incorrect predictions
        request_data = analysis_data.get("request", {})
        context = request_data.get("context", "")
        predicted_verdict = response_data.get("verdict", "supported")
        predicted_hallucinated = predicted_verdict == "hallucinated"
        # Extract the text of spans the system flagged as hallucinated
        predicted_spans = [
            s["text"] if isinstance(s, dict) else s.text
            for s in response_data.get("hallucinated_spans", [])
        ]
        errors_stored = await self._error_correction.store_errors(
            feedback, signals, context,
            predicted_hallucinated=predicted_hallucinated,
            predicted_spans=predicted_spans,
        )
        logger.info("Error memories stored: %d", errors_stored)

        # Run the self-improvement loop (patterns + strategy metrics)
        patterns_updated, patterns_created, strategies_adjusted = (
            await self._updater.process_feedback(feedback, signals, analysis_data)
        )

        # Get updated accuracy
        summary = await self._updater.get_improvement_summary()
        all_metrics = summary.get("strategies", {})
        avg_f1 = None
        if all_metrics:
            f1s = [m["f1"] for m in all_metrics.values() if m["total_evaluations"] > 0]
            avg_f1 = sum(f1s) / len(f1s) if f1s else None

        return FeedbackResponse(
            request_id=feedback.request_id,
            patterns_updated=patterns_updated,
            patterns_created=patterns_created,
            strategies_adjusted=strategies_adjusted,
            new_accuracy=avg_f1,
        )

    async def get_improvement_summary(self) -> dict:
        """Get a summary of how detection has improved."""
        summary = await self._updater.get_improvement_summary()
        # Add error memory count
        memories = await self._store.get_all_error_memories()
        summary["error_memories"] = len(memories)
        return summary
