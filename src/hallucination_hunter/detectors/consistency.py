"""Layer 1: Semantic Consistency Detector.

Uses an LLM to extract claims from the answer, then checks whether
each claim is supported by the provided context.
"""

from __future__ import annotations

import json
import logging
import time

from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.models.schemas import (
    AnalysisRequest,
    ClaimSpan,
    ClaimType,
    DetectionSignal,
)

logger = logging.getLogger(__name__)

CLAIM_EXTRACTION_PROMPT = """You are a claim extraction system. Given a question and an answer, extract all discrete factual claims from the answer.

For each claim, provide:
- text: the exact text span from the answer
- start_idx: character offset where the claim starts in the answer
- end_idx: character offset where the claim ends in the answer
- claim_type: one of [factual, temporal, numerical, attribution, definition, causal, comparative, unknown]

Return a JSON array of claims. If there are no factual claims, return an empty array.

Question: {question}
Answer: {answer}

Respond ONLY with a JSON array, no other text."""

CONSISTENCY_CHECK_PROMPT = """You are a hallucination detector. For each claim, determine if it is SUPPORTED by the given context, or if it appears to be HALLUCINATED (not supported or contradicted by the context).

Context:
{context}

Claims to verify:
{claims}

For each claim, respond with:
- claim_text: the claim being checked
- supported: true if the context supports this claim, false if not
- confidence: 0.0-1.0 how confident you are
- reasoning: brief explanation

Respond ONLY with a JSON array of results, no other text."""


class ConsistencyDetector:
    """Layer 1: Checks if answer claims are supported by the provided context."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self._client = client or create_client()
        self._model = config.INFERENCE_MODEL

    async def extract_claims(self, request: AnalysisRequest) -> list[ClaimSpan]:
        """Extract discrete factual claims from the answer."""
        t0 = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": CLAIM_EXTRACTION_PROMPT.format(
                        question=request.question,
                        answer=request.answer,
                    ),
                }
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "[]"
        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug("Claim extraction took %.1fms", elapsed)

        try:
            parsed = json.loads(raw)
            # Handle both {"claims": [...]} and bare [...]
            if isinstance(parsed, dict):
                items = parsed.get("claims", parsed.get("results", []))
            else:
                items = parsed

            claims = []
            for item in items:
                claim_type_str = item.get("claim_type", "unknown")
                try:
                    ct = ClaimType(claim_type_str)
                except ValueError:
                    ct = ClaimType.UNKNOWN

                claims.append(
                    ClaimSpan(
                        text=item["text"],
                        start_idx=item.get("start_idx", 0),
                        end_idx=item.get("end_idx", len(item["text"])),
                        claim_type=ct,
                    )
                )
            return claims
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to parse claim extraction response: %s", e)
            return []

    async def check_consistency(
        self, context: str, claims: list[ClaimSpan]
    ) -> list[DetectionSignal]:
        """Check each claim against the context for consistency."""
        if not claims:
            return []

        claims_text = json.dumps(
            [{"claim_text": c.text, "claim_type": c.claim_type.value} for c in claims]
        )

        t0 = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": CONSISTENCY_CHECK_PROMPT.format(
                        context=context, claims=claims_text
                    ),
                }
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "[]"
        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug("Consistency check took %.1fms", elapsed)

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                results = parsed.get("results", parsed.get("claims", []))
            else:
                results = parsed

            signals = []
            for i, result in enumerate(results):
                claim = claims[i] if i < len(claims) else claims[-1]
                supported = result.get("supported", True)
                confidence = float(result.get("confidence", 0.5))

                signals.append(
                    DetectionSignal(
                        layer="consistency",
                        claim=claim,
                        is_hallucinated=not supported,
                        confidence=confidence,
                        reasoning=result.get("reasoning", ""),
                    )
                )
            return signals
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to parse consistency check response: %s", e)
            return []

    async def detect(self, request: AnalysisRequest) -> tuple[list[ClaimSpan], list[DetectionSignal]]:
        """Full Layer 1 detection: extract claims then check consistency."""
        claims = await self.extract_claims(request)
        signals = await self.check_consistency(request.context, claims)
        return claims, signals
