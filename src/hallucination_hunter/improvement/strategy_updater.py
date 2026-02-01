"""Self-Improvement Loop: Strategy Updater + Pattern Extraction.

This is the core self-improvement mechanism. After receiving ground truth feedback,
the system:
1. Evaluates which detection strategies were correct/incorrect
2. Updates strategy metrics (strengthen good, weaken bad)
3. Analyzes WHY errors occurred
4. Generates NEW detection patterns from observed errors
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.models.schemas import (
    ClaimType,
    DetectionSignal,
    FeedbackRequest,
    Pattern,
    StrategyMetrics,
)
from hallucination_hunter.store.pattern_store import PatternStore

logger = logging.getLogger(__name__)

PATTERN_GENERATION_PROMPT = """You are a hallucination pattern analyst. Based on feedback about correct and incorrect hallucination detections, generate new detection patterns.

Analysis context:
- The following claims were analyzed with their detection results and ground truth.
- Your job is to identify NEW patterns that could improve future detection.

Detection results:
{detection_results}

Ground truth:
{ground_truth}

Existing patterns (avoid duplicates):
{existing_patterns}

Generate 0-3 new patterns. For each pattern:
- description: What this pattern detects
- claim_type: one of [factual, temporal, numerical, attribution, definition, causal, comparative, unknown]
- condition: When this pattern should fire (natural language)
- hallucination_rate: Estimated rate (0.0-1.0) of hallucination when this condition is true

Only generate patterns if you see a clear signal in the data. Quality over quantity.

Respond with a JSON object: {{"patterns": [...]}}. If no new patterns, return {{"patterns": []}}."""


class StrategyUpdater:
    """Processes ground truth feedback to update strategies and generate new patterns."""

    def __init__(
        self,
        store: PatternStore,
        client: AsyncOpenAI | None = None,
    ):
        self._store = store
        self._client = client or create_client()
        self._model = config.INFERENCE_MODEL

    async def process_feedback(
        self,
        feedback: FeedbackRequest,
        signals: list[DetectionSignal],
        analysis_data: dict,
    ) -> tuple[int, int, int]:
        """
        Process ground truth feedback and update strategies.

        Returns:
            (patterns_updated, patterns_created, strategies_adjusted)
        """
        patterns_updated = await self._update_pattern_accuracy(feedback, signals)
        strategies_adjusted = await self._update_strategy_metrics(feedback, signals)
        patterns_created = await self._generate_new_patterns(feedback, signals, analysis_data)

        logger.info(
            "Feedback processed: %d patterns updated, %d created, %d strategies adjusted",
            patterns_updated,
            patterns_created,
            strategies_adjusted,
        )
        return patterns_updated, patterns_created, strategies_adjusted

    async def _update_pattern_accuracy(
        self, feedback: FeedbackRequest, signals: list[DetectionSignal]
    ) -> int:
        """Update pattern confidence scores based on whether they were correct."""
        updated = 0
        hallucinated_texts = {s.text for s in feedback.hallucinated_spans}

        # Update patterns from pattern-layer signals
        pattern_signals = [s for s in signals if s.layer == "pattern"]
        for sig in pattern_signals:
            actual_hallucinated = sig.claim.text in hallucinated_texts
            was_correct = sig.is_hallucinated == actual_hallucinated

            patterns = await self._store.get_patterns_by_type(sig.claim.claim_type)
            for pattern in patterns:
                pattern.update_accuracy(was_correct)
                await self._store.save_pattern(pattern)
                updated += 1

        # Also update seed/new patterns using consistency signals so they
        # accumulate observations even before the pattern detector fires.
        consistency_signals = [s for s in signals if s.layer == "consistency"]
        for sig in consistency_signals:
            actual_hallucinated = sig.claim.text in hallucinated_texts
            patterns = await self._store.get_patterns_by_type(sig.claim.claim_type)
            for pattern in patterns:
                if pattern.times_seen == 0:
                    # Bootstrap: give new patterns their first observations
                    was_correct = (pattern.hallucination_rate >= 0.5) == actual_hallucinated
                    pattern.update_accuracy(was_correct)
                    await self._store.save_pattern(pattern)
                    updated += 1

        return updated

    async def _update_strategy_metrics(
        self, feedback: FeedbackRequest, signals: list[DetectionSignal]
    ) -> int:
        """Update per-layer strategy metrics."""
        adjusted = 0
        hallucinated_texts = {s.text for s in feedback.hallucinated_spans}

        layers = set(s.layer for s in signals)
        for layer in layers:
            metrics = await self._store.get_metrics(layer)
            if not metrics:
                metrics = StrategyMetrics(strategy_name=layer)

            layer_signals = [s for s in signals if s.layer == layer]
            for sig in layer_signals:
                actual = sig.claim.text in hallucinated_texts
                predicted = sig.is_hallucinated
                metrics.total_evaluations += 1

                if predicted and actual:
                    metrics.true_positives += 1
                elif predicted and not actual:
                    metrics.false_positives += 1
                elif not predicted and actual:
                    metrics.false_negatives += 1
                else:
                    metrics.true_negatives += 1

            await self._store.save_metrics(metrics)
            adjusted += 1

        return adjusted

    async def _generate_new_patterns(
        self,
        feedback: FeedbackRequest,
        signals: list[DetectionSignal],
        analysis_data: dict,
    ) -> int:
        """Use LLM to analyze errors and generate new detection patterns."""
        # Build context about what went wrong/right
        hallucinated_texts = {s.text for s in feedback.hallucinated_spans}

        detection_results = []
        for sig in signals:
            actual = sig.claim.text in hallucinated_texts
            detection_results.append(
                {
                    "claim": sig.claim.text,
                    "claim_type": sig.claim.claim_type.value,
                    "layer": sig.layer,
                    "predicted_hallucinated": sig.is_hallucinated,
                    "actual_hallucinated": actual,
                    "correct": sig.is_hallucinated == actual,
                    "confidence": sig.confidence,
                    "reasoning": sig.reasoning,
                }
            )

        ground_truth = {
            "overall_hallucinated": feedback.is_hallucinated,
            "hallucinated_spans": [s.text for s in feedback.hallucinated_spans],
            "notes": feedback.notes,
        }

        existing = await self._store.get_all_patterns()
        existing_json = json.dumps(
            [{"description": p.description, "condition": p.condition} for p in existing]
        )

        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": PATTERN_GENERATION_PROMPT.format(
                        detection_results=json.dumps(detection_results, indent=2),
                        ground_truth=json.dumps(ground_truth, indent=2),
                        existing_patterns=existing_json,
                    ),
                }
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or '{"patterns": []}'

        try:
            parsed = json.loads(raw)
            new_patterns = parsed.get("patterns", [])
            created = 0

            for p_data in new_patterns:
                try:
                    ct = ClaimType(p_data.get("claim_type", "unknown"))
                except ValueError:
                    ct = ClaimType.UNKNOWN

                pattern = Pattern(
                    description=p_data["description"],
                    claim_type=ct,
                    condition=p_data["condition"],
                    hallucination_rate=float(p_data.get("hallucination_rate", 0.5)),
                    confidence=0.5,  # Start with neutral confidence
                )
                await self._store.save_pattern(pattern)
                created += 1
                logger.info("New pattern created: %s", pattern.description)

            return created
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to parse pattern generation response: %s", e)
            return 0

    async def get_improvement_summary(self) -> dict:
        """Get a summary of how detection has improved over time."""
        all_metrics = await self._store.get_all_metrics()
        all_patterns = await self._store.get_all_patterns()
        analysis_count = await self._store.get_analysis_count()

        return {
            "total_analyses": analysis_count,
            "total_patterns": len(all_patterns),
            "active_patterns": len(
                [p for p in all_patterns if p.times_seen >= config.MIN_PATTERN_OBSERVATIONS]
            ),
            "strategies": {
                m.strategy_name: {
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1": round(m.f1, 4),
                    "total_evaluations": m.total_evaluations,
                }
                for m in all_metrics
            },
            "patterns": [
                {
                    "description": p.description,
                    "claim_type": p.claim_type.value,
                    "hallucination_rate": round(p.hallucination_rate, 3),
                    "confidence": round(p.confidence, 3),
                    "times_seen": p.times_seen,
                }
                for p in sorted(all_patterns, key=lambda x: x.confidence, reverse=True)
            ],
        }
