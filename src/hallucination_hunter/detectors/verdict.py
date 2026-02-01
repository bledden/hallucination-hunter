"""Verdict Engine: Aggregates signals from all detection layers into a final verdict.

Supports dynamic weight adjustment: after receiving ground truth feedback, layer weights
are shifted based on each layer's measured F1 score. Layers that perform better get
higher weight, creating a visible self-improvement loop.
"""

from __future__ import annotations

import logging

from hallucination_hunter.models.schemas import (
    ClaimSpan,
    DetectionSignal,
    HallucinationVerdict,
    StrategyMetrics,
)

logger = logging.getLogger(__name__)

# Starting weights — used until we have enough feedback to compute dynamic weights.
# Error correction gets high weight because it fires rarely (only on recognized past errors)
# but with high precision when it does fire.
DEFAULT_LAYER_WEIGHTS = {
    "consistency": 0.40,
    "pattern": 0.15,
    "web_verification": 0.15,
    "error_correction": 0.30,
}

# Minimum weight floor — no layer drops below this even if its F1 is 0
MIN_WEIGHT = 0.10


class VerdictEngine:
    """Aggregates detection signals from all layers into a final hallucination verdict.

    Weights can be recalculated from StrategyMetrics so that layers that prove
    more accurate over time get more influence on the verdict.
    """

    def __init__(self, layer_weights: dict[str, float] | None = None):
        self._weights = dict(layer_weights or DEFAULT_LAYER_WEIGHTS)

    def update_weights_from_metrics(self, metrics: list[StrategyMetrics]) -> None:
        """Recalculate layer weights proportional to each layer's F1 score.

        Layers with no evaluations yet keep their default weight.
        """
        scored: dict[str, float] = {}
        for m in metrics:
            if m.total_evaluations >= 5:  # need enough data to trust the metric
                # Use F1 as the quality signal, with a floor of MIN_WEIGHT
                scored[m.strategy_name] = max(m.f1, MIN_WEIGHT)

        if not scored:
            return  # not enough data yet, keep defaults

        # Merge: scored layers get F1-proportional weights, others keep default
        raw: dict[str, float] = {}
        for layer, default_w in DEFAULT_LAYER_WEIGHTS.items():
            if layer in scored:
                raw[layer] = scored[layer]
            else:
                raw[layer] = default_w

        # Normalize so weights sum to 1.0
        total = sum(raw.values())
        if total > 0:
            self._weights = {k: v / total for k, v in raw.items()}

        logger.info("Dynamic weights updated: %s", {k: round(v, 3) for k, v in self._weights.items()})

    def aggregate(
        self, claims: list[ClaimSpan], signals: list[DetectionSignal]
    ) -> tuple[HallucinationVerdict, float, list[ClaimSpan], str]:
        """
        Aggregate all signals into a final verdict.

        Returns:
            (verdict, confidence, hallucinated_spans, reasoning)
        """
        if not claims:
            return HallucinationVerdict.SUPPORTED, 1.0, [], "No claims to evaluate."

        if not signals:
            return (
                HallucinationVerdict.UNCERTAIN,
                0.0,
                [],
                "No detection signals available.",
            )

        # Group signals by claim text
        claim_signals: dict[str, list[DetectionSignal]] = {}
        for signal in signals:
            key = signal.claim.text
            if key not in claim_signals:
                claim_signals[key] = []
            claim_signals[key].append(signal)

        hallucinated_spans: list[ClaimSpan] = []
        claim_scores: list[float] = []
        reasoning_parts: list[str] = []

        for claim in claims:
            sigs = claim_signals.get(claim.text, [])
            if not sigs:
                claim_scores.append(0.0)
                continue

            # Check for error correction override: if error_correction layer
            # fires with high confidence (>= 0.8), it directly determines the
            # claim's score. This is the key self-improvement mechanism —
            # learned corrections from past mistakes override other signals.
            correction_sigs = [s for s in sigs if s.layer == "error_correction" and s.confidence >= 0.8]
            other_sigs = [s for s in sigs if s.layer != "error_correction"]

            claim_reasons = []

            if correction_sigs:
                # Error correction override: use correction as dominant signal
                best_correction = max(correction_sigs, key=lambda s: s.confidence)
                correction_score = best_correction.confidence if best_correction.is_hallucinated else (1.0 - best_correction.confidence)

                # Blend: 70% correction, 30% other signals
                other_score = 0.0
                other_weight = 0.0
                for sig in other_sigs:
                    w = self._weights.get(sig.layer, 0.1)
                    score = sig.confidence if sig.is_hallucinated else (1.0 - sig.confidence)
                    other_score += score * w
                    other_weight += w
                    label = "HAL" if sig.is_hallucinated else "OK"
                    claim_reasons.append(f"{sig.layer}={label}({sig.confidence:.2f})")

                other_avg = other_score / other_weight if other_weight > 0 else 0.5
                avg_score = 0.7 * correction_score + 0.3 * other_avg

                label = "HAL" if best_correction.is_hallucinated else "OK"
                claim_reasons.insert(0, f"ERROR_CORRECTION={label}({best_correction.confidence:.2f})[OVERRIDE]")
            else:
                # Standard weighted average of hallucination signals
                weighted_score = 0.0
                total_weight = 0.0

                for sig in sigs:
                    w = self._weights.get(sig.layer, 0.1)
                    score = sig.confidence if sig.is_hallucinated else (1.0 - sig.confidence)
                    weighted_score += score * w
                    total_weight += w
                    label = "HAL" if sig.is_hallucinated else "OK"
                    claim_reasons.append(
                        f"{sig.layer}={label}({sig.confidence:.2f})[w={w:.2f}]"
                    )

                avg_score = weighted_score / total_weight if total_weight > 0 else 0.0

            claim_scores.append(avg_score)

            if avg_score >= 0.5:
                hallucinated_spans.append(claim)
                reasoning_parts.append(
                    f"'{claim.text[:60]}...' flagged: {', '.join(claim_reasons)}"
                )

        # Overall verdict
        if not claim_scores:
            overall = 0.0
        else:
            overall = sum(claim_scores) / len(claim_scores)

        if hallucinated_spans:
            verdict = HallucinationVerdict.HALLUCINATED
        elif overall >= 0.3:
            verdict = HallucinationVerdict.UNCERTAIN
        else:
            verdict = HallucinationVerdict.SUPPORTED

        reasoning = "; ".join(reasoning_parts) if reasoning_parts else "All claims appear supported."

        return verdict, min(overall, 1.0), hallucinated_spans, reasoning
