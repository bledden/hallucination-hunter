"""Error Correction Layer: Learns from past mistakes to override future verdicts.

This is the core self-improvement mechanism. When the system makes an error
(false positive or false negative) and receives ground truth feedback, it stores
a memory of that error keyed by (claim_text, context_hash). On subsequent
analyses, if it encounters the same claim in the same context, it applies a
high-confidence correction signal that overrides the original prediction.

For claims in new contexts, the system uses the LLM to check if the claim
is semantically similar enough to a past error to warrant a correction.

This creates a direct, visible improvement loop:
  Iteration 1: System incorrectly says "Arthur Samuel coined ML in 1959" is supported
  Iteration 2: Exact match found -> correction signal says "hallucinated" -> verdict flips
"""

from __future__ import annotations

import hashlib
import json
import logging

from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.models.schemas import (
    ClaimSpan,
    ClaimType,
    DetectionSignal,
    ErrorMemory,
    FeedbackRequest,
)
from hallucination_hunter.store.pattern_store import PatternStore

logger = logging.getLogger(__name__)


def _context_hash(context: str) -> str:
    """Create a short hash of the context for matching."""
    return hashlib.sha256(context.strip().encode()).hexdigest()[:16]


class ErrorCorrectionDetector:
    """Uses stored error memories to correct predictions on similar claims.

    Two matching strategies:
    1. Exact match: same claim text + same context hash -> high confidence correction
    2. Fuzzy match: same claim text, different context -> moderate confidence correction
    """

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
        """Check claims against error memories and generate correction signals."""
        if not claims:
            return []

        memories = await self._store.get_all_error_memories()
        if not memories:
            return []

        ctx_hash = _context_hash(context)
        signals = []

        # Build lookup indexes
        exact_index: dict[tuple[str, str], ErrorMemory] = {}  # (claim_text, ctx_hash) -> memory
        text_index: dict[str, list[ErrorMemory]] = {}  # claim_text -> [memories]

        for m in memories:
            m_ctx_hash = _context_hash(m.context_summary)
            key = (m.claim_text.strip(), m_ctx_hash)
            exact_index[key] = m

            text = m.claim_text.strip()
            if text not in text_index:
                text_index[text] = []
            text_index[text].append(m)

        for claim in claims:
            claim_text = claim.text.strip()
            claim_lower = claim_text.lower()

            # Strategy 1: Exact match (same claim + same context)
            exact_key = (claim_text, ctx_hash)
            if exact_key in exact_index:
                memory = exact_index[exact_key]
                signals.append(
                    DetectionSignal(
                        layer="error_correction",
                        claim=claim,
                        is_hallucinated=memory.was_hallucinated,
                        confidence=0.95,  # Very high - exact match
                        reasoning=(
                            f"Exact correction: previously misclassified this claim "
                            f"(was predicted={'hallucinated' if memory.original_prediction else 'supported'}, "
                            f"actually {'hallucinated' if memory.was_hallucinated else 'supported'})"
                        ),
                    )
                )
                memory.times_applied += 1
                await self._store.save_error_memory(memory)
                logger.info(
                    "Exact error correction on '%s'",
                    claim_text[:50],
                )
                continue

            # Strategy 2: Text match (same claim text, possibly different context)
            if claim_text in text_index:
                memory = text_index[claim_text][-1]
                signals.append(
                    DetectionSignal(
                        layer="error_correction",
                        claim=claim,
                        is_hallucinated=memory.was_hallucinated,
                        confidence=0.80,  # High but less than exact
                        reasoning=(
                            f"Text-match correction: '{claim_text[:50]}' "
                            f"(truth={'hallucinated' if memory.was_hallucinated else 'supported'})"
                        ),
                    )
                )
                memory.times_applied += 1
                await self._store.save_error_memory(memory)
                logger.info(
                    "Text-match error correction on '%s'",
                    claim_text[:50],
                )
                continue

            # Strategy 3: Substring match — handles cases where the LLM extracts
            # slightly different claim text than what was stored from ground truth.
            # e.g., stored: "first coined by Arthur Samuel in 1959 at IBM"
            #       claim: "It was first coined by Arthur Samuel in 1959 at IBM."
            best_match: ErrorMemory | None = None
            best_overlap = 0
            for m in memories:
                m_text = m.claim_text.strip().lower()
                # Check if either is a substring of the other
                if m_text in claim_lower or claim_lower in m_text:
                    overlap = min(len(m_text), len(claim_lower))
                    if overlap > best_overlap and overlap >= 15:  # minimum 15 chars to avoid trivial matches
                        best_overlap = overlap
                        best_match = m

            if best_match is not None:
                # Use slightly lower confidence for substring matches
                conf = 0.90 if _context_hash(best_match.context_summary) == ctx_hash else 0.75
                signals.append(
                    DetectionSignal(
                        layer="error_correction",
                        claim=claim,
                        is_hallucinated=best_match.was_hallucinated,
                        confidence=conf,
                        reasoning=(
                            f"Substring correction: claim matches stored error "
                            f"'{best_match.claim_text[:50]}' "
                            f"(truth={'hallucinated' if best_match.was_hallucinated else 'supported'})"
                        ),
                    )
                )
                best_match.times_applied += 1
                await self._store.save_error_memory(best_match)
                logger.info(
                    "Substring error correction on '%s' (matched '%s')",
                    claim_text[:40],
                    best_match.claim_text[:40],
                )

        return signals

    async def store_errors(
        self,
        feedback: FeedbackRequest,
        signals: list[DetectionSignal],
        context: str,
        predicted_hallucinated: bool = False,
        predicted_spans: list[str] | None = None,
    ) -> int:
        """Store error memories from incorrect predictions for future correction.

        Three strategies:
        1. Per-claim: Compare each consistency signal against ground truth using
           substring matching.
        2a. Whole-example FN: If the system missed hallucinations, store GT spans
            directly so they get flagged next time.
        2b. Whole-example FP: If the system wrongly flagged supported claims, store
            those claims so they get corrected next time.
        """
        hallucinated_texts = {s.text.strip() for s in feedback.hallucinated_spans}
        predicted_spans = predicted_spans or []
        stored = 0
        ctx_hash = _context_hash(context)

        # Check existing memories to avoid storing duplicates
        existing = await self._store.get_all_error_memories()
        existing_keys: set[tuple[str, str]] = set()
        for m in existing:
            m_hash = _context_hash(m.context_summary)
            existing_keys.add((m.claim_text.strip(), m_hash))

        def _is_hallucinated_by_gt(claim_text: str) -> bool:
            """Check if a claim matches any ground truth hallucinated span.
            Uses substring matching: if the GT span is contained in the claim
            or the claim is contained in the GT span, it's a match."""
            ct = claim_text.strip().lower()
            for gt in hallucinated_texts:
                gt_lower = gt.lower()
                if ct in gt_lower or gt_lower in ct:
                    return True
            return False

        # Strategy 1: Per-claim error detection from consistency signals
        seen_claims: set[str] = set()
        for sig in signals:
            if sig.claim.text in seen_claims:
                continue
            if sig.layer != "consistency":
                continue
            seen_claims.add(sig.claim.text)

            actual_hallucinated = _is_hallucinated_by_gt(sig.claim.text)
            predicted = sig.is_hallucinated

            # Only store if the system was WRONG
            if predicted != actual_hallucinated:
                claim_text = sig.claim.text.strip()
                key = (claim_text, ctx_hash)

                if key in existing_keys:
                    continue

                memory = ErrorMemory(
                    claim_text=sig.claim.text,
                    claim_type=sig.claim.claim_type,
                    was_hallucinated=actual_hallucinated,
                    original_prediction=predicted,
                    context_summary=context,
                    correction_confidence=0.95,
                )
                await self._store.save_error_memory(memory)
                existing_keys.add(key)
                stored += 1
                logger.info(
                    "Per-claim error stored: '%s' (predicted=%s, actual=%s)",
                    sig.claim.text[:60],
                    predicted,
                    actual_hallucinated,
                )

        # Strategy 2: Whole-example error correction
        # If the overall verdict was wrong, store corrections for future iterations.
        actual_is_hallucinated = feedback.is_hallucinated
        if actual_is_hallucinated != predicted_hallucinated:
            # Case A: False negative — system said supported but it's hallucinated.
            # Store GT hallucinated spans so the system flags them next time.
            if actual_is_hallucinated and feedback.hallucinated_spans:
                for span in feedback.hallucinated_spans:
                    span_text = span.text.strip()
                    key = (span_text, ctx_hash)
                    if key in existing_keys:
                        continue

                    memory = ErrorMemory(
                        claim_text=span.text,
                        claim_type=span.claim_type,
                        was_hallucinated=True,
                        original_prediction=False,
                        context_summary=context,
                        correction_confidence=0.95,
                    )
                    await self._store.save_error_memory(memory)
                    existing_keys.add(key)
                    stored += 1
                    logger.info(
                        "FN correction stored: '%s' (missed hallucination)",
                        span.text[:60],
                    )

            # Case B: False positive — system said hallucinated but it's supported.
            # Store the claims the system wrongly flagged so they get corrected.
            if not actual_is_hallucinated and predicted_spans:
                for span_text in predicted_spans:
                    text = span_text.strip()
                    if len(text) < 10:
                        continue  # skip very short claims
                    key = (text, ctx_hash)
                    if key in existing_keys:
                        continue

                    memory = ErrorMemory(
                        claim_text=text,
                        claim_type=ClaimType.UNKNOWN,
                        was_hallucinated=False,  # actually supported
                        original_prediction=True,  # system wrongly said hallucinated
                        context_summary=context,
                        correction_confidence=0.95,
                    )
                    await self._store.save_error_memory(memory)
                    existing_keys.add(key)
                    stored += 1
                    logger.info(
                        "FP correction stored: '%s' (wrongly flagged)",
                        text[:60],
                    )

        return stored
