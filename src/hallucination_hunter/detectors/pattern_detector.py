"""Layer 3: Pattern-Based Detector.

Uses learned patterns from the Redis store to detect hallucinations.
This is the self-improving layer — patterns are extracted from the agent's
own history of correct/incorrect detections.
"""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.models.schemas import (
    ClaimSpan,
    DetectionSignal,
    Pattern,
)
from hallucination_hunter.store.pattern_store import PatternStore

logger = logging.getLogger(__name__)

PATTERN_MATCH_PROMPT = """You are a pattern matching system for hallucination detection.

Given a list of claims and a set of learned hallucination patterns with confidence scores, determine which patterns apply to each claim. Prioritize patterns with higher confidence scores — they have been validated by past feedback.

Claims:
{claims}

Learned patterns (sorted by confidence, highest first):
{patterns}

For each claim, check the patterns whose claim_type matches and determine if the pattern's condition applies to the claim in context. Only match patterns that genuinely apply.

Return a JSON object with a "results" key containing an array where each element has:
- claim_text: the claim being checked
- matched_patterns: array of objects with pattern_id, match_confidence (0-1), and reasoning

If a claim matches no patterns, still include it with an empty matched_patterns array."""


class PatternDetector:
    """Layer 3: Uses learned patterns to detect likely hallucinations."""

    def __init__(
        self,
        store: PatternStore,
        client: AsyncOpenAI | None = None,
    ):
        self._store = store
        self._client = client or create_client()
        self._model = config.INFERENCE_MODEL

    async def detect(
        self, claims: list[ClaimSpan], context: str
    ) -> list[DetectionSignal]:
        """Match claims against learned patterns."""
        if not claims:
            return []

        patterns = await self._store.get_active_patterns()
        if not patterns:
            logger.info("No active patterns available yet")
            return []

        # Sort by confidence descending and limit to top 20 to avoid overwhelming the LLM
        patterns.sort(key=lambda p: (p.confidence, p.times_seen), reverse=True)
        patterns = patterns[:20]

        # Get claim types present so we can prioritize relevant patterns
        claim_types = {c.claim_type.value for c in claims}

        claims_json = json.dumps(
            [{"claim_text": c.text, "claim_type": c.claim_type.value} for c in claims]
        )
        patterns_json = json.dumps(
            [
                {
                    "pattern_id": str(p.id),
                    "description": p.description,
                    "condition": p.condition,
                    "claim_type": p.claim_type.value,
                    "hallucination_rate": p.hallucination_rate,
                    "confidence": round(p.confidence, 3),
                }
                for p in patterns
            ]
        )

        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": PATTERN_MATCH_PROMPT.format(
                        claims=claims_json, patterns=patterns_json
                    ),
                }
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "[]"

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                results = parsed.get("results", parsed.get("claims", []))
            else:
                results = parsed

            pattern_map = {str(p.id): p for p in patterns}
            signals = []

            for i, result in enumerate(results):
                claim = claims[i] if i < len(claims) else claims[-1]
                matched = result.get("matched_patterns", [])

                if not matched:
                    continue

                # Aggregate pattern signals: weighted by pattern confidence and match confidence
                weighted_hallucination_score = 0.0
                total_weight = 0.0
                reasons = []

                for match in matched:
                    pid = match.get("pattern_id", "")
                    match_conf = float(match.get("match_confidence", 0.0))
                    pattern = pattern_map.get(pid)
                    if not pattern or match_conf < 0.3:
                        continue

                    weight = pattern.confidence * match_conf
                    weighted_hallucination_score += pattern.hallucination_rate * weight
                    total_weight += weight
                    reasons.append(
                        f"[{pattern.description}] (match={match_conf:.2f}, "
                        f"hal_rate={pattern.hallucination_rate:.2f})"
                    )

                if total_weight > 0:
                    avg_score = weighted_hallucination_score / total_weight
                    signals.append(
                        DetectionSignal(
                            layer="pattern",
                            claim=claim,
                            is_hallucinated=avg_score >= config.PATTERN_THRESHOLD,
                            confidence=min(avg_score, 1.0),
                            reasoning="; ".join(reasons),
                        )
                    )

            return signals
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to parse pattern match response: %s", e)
            return []
