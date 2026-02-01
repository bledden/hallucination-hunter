"""Redis-backed pattern store for learned hallucination detection patterns."""

from __future__ import annotations

import json
import logging
from uuid import UUID

import redis.asyncio as redis

from hallucination_hunter.config import config
from hallucination_hunter.models.schemas import (
    ClaimType,
    ErrorMemory,
    Pattern,
    StrategyMetrics,
)

logger = logging.getLogger(__name__)

PATTERNS_KEY = "hh:patterns"
METRICS_KEY = "hh:strategy_metrics"
HISTORY_KEY = "hh:analysis_history"
ERRORS_KEY = "hh:error_memories"


class PatternStore:
    """Redis-backed store for hallucination detection patterns and metrics."""

    def __init__(self, redis_url: str | None = None):
        self._redis_url = redis_url or config.REDIS_URL
        self._redis: redis.Redis | None = None

    async def connect(self) -> None:
        self._redis = redis.from_url(self._redis_url, decode_responses=True)
        await self._redis.ping()
        logger.info("Connected to Redis at %s", self._redis_url)

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()

    @property
    def redis(self) -> redis.Redis:
        if self._redis is None:
            raise RuntimeError("PatternStore not connected. Call connect() first.")
        return self._redis

    # --- Pattern CRUD ---

    async def save_pattern(self, pattern: Pattern) -> None:
        await self.redis.hset(PATTERNS_KEY, str(pattern.id), pattern.model_dump_json())

    async def get_pattern(self, pattern_id: UUID) -> Pattern | None:
        data = await self.redis.hget(PATTERNS_KEY, str(pattern_id))
        if data:
            return Pattern.model_validate_json(data)
        return None

    async def get_all_patterns(self) -> list[Pattern]:
        raw = await self.redis.hgetall(PATTERNS_KEY)
        return [Pattern.model_validate_json(v) for v in raw.values()]

    async def get_patterns_by_type(self, claim_type: ClaimType) -> list[Pattern]:
        all_patterns = await self.get_all_patterns()
        return [p for p in all_patterns if p.claim_type == claim_type]

    async def delete_pattern(self, pattern_id: UUID) -> None:
        await self.redis.hdel(PATTERNS_KEY, str(pattern_id))

    async def get_active_patterns(self, min_confidence: float = 0.0) -> list[Pattern]:
        """Get patterns eligible for detection.

        New patterns (times_seen == 0) are included so they can start
        accumulating observations.  Patterns that have been seen enough
        times but have very low confidence are excluded to avoid noise.
        """
        all_patterns = await self.get_all_patterns()
        return [
            p
            for p in all_patterns
            if (
                # New patterns always participate so they can be evaluated
                p.times_seen < config.MIN_PATTERN_OBSERVATIONS
                # Established patterns must still have reasonable confidence
                or p.confidence >= min_confidence
            )
        ]

    # --- Strategy Metrics ---

    async def save_metrics(self, metrics: StrategyMetrics) -> None:
        await self.redis.hset(METRICS_KEY, metrics.strategy_name, metrics.model_dump_json())

    async def get_metrics(self, strategy_name: str) -> StrategyMetrics | None:
        data = await self.redis.hget(METRICS_KEY, strategy_name)
        if data:
            return StrategyMetrics.model_validate_json(data)
        return None

    async def get_all_metrics(self) -> list[StrategyMetrics]:
        raw = await self.redis.hgetall(METRICS_KEY)
        return [StrategyMetrics.model_validate_json(v) for v in raw.values()]

    # --- Analysis History ---

    async def save_analysis(self, request_id: UUID, data: dict) -> None:
        await self.redis.hset(HISTORY_KEY, str(request_id), json.dumps(data, default=str))

    async def get_analysis(self, request_id: UUID) -> dict | None:
        raw = await self.redis.hget(HISTORY_KEY, str(request_id))
        if raw:
            return json.loads(raw)
        return None

    async def get_analysis_count(self) -> int:
        return await self.redis.hlen(HISTORY_KEY)

    # --- Error Memories ---

    async def save_error_memory(self, memory: ErrorMemory) -> None:
        await self.redis.hset(ERRORS_KEY, str(memory.id), memory.model_dump_json())

    async def get_all_error_memories(self) -> list[ErrorMemory]:
        raw = await self.redis.hgetall(ERRORS_KEY)
        return [ErrorMemory.model_validate_json(v) for v in raw.values()]

    async def get_error_memories_by_type(self, claim_type: ClaimType) -> list[ErrorMemory]:
        all_memories = await self.get_all_error_memories()
        return [m for m in all_memories if m.claim_type == claim_type]

    # --- Seed Patterns ---

    async def seed_initial_patterns(self) -> int:
        """Seed the store with initial hallucination detection patterns."""
        existing = await self.get_all_patterns()
        if existing:
            return 0

        seed_patterns = [
            Pattern(
                description="Date claims are frequently hallucinated",
                claim_type=ClaimType.TEMPORAL,
                condition="Claim contains a specific date (day/month/year)",
                hallucination_rate=0.35,
                confidence=0.5,
            ),
            Pattern(
                description="Precise numerical claims with many significant digits are often fabricated",
                claim_type=ClaimType.NUMERICAL,
                condition="Numerical claim with more than 3 significant digits",
                hallucination_rate=0.40,
                confidence=0.5,
            ),
            Pattern(
                description="Attribution claims are hallucinated frequently",
                claim_type=ClaimType.ATTRIBUTION,
                condition="Claim attributes a statement to a specific person or organization",
                hallucination_rate=0.30,
                confidence=0.5,
            ),
            Pattern(
                description="Causal claims without context support tend to be hallucinated",
                claim_type=ClaimType.CAUSAL,
                condition="Claim asserts a causal relationship not present in context",
                hallucination_rate=0.45,
                confidence=0.5,
            ),
            Pattern(
                description="Comparative claims often lack factual basis",
                claim_type=ClaimType.COMPARATIVE,
                condition="Claim makes a comparison (larger, faster, more, etc.) not in context",
                hallucination_rate=0.30,
                confidence=0.5,
            ),
            Pattern(
                description="Definitions of technical terms may be subtly wrong",
                claim_type=ClaimType.DEFINITION,
                condition="Claim defines or explains a technical concept",
                hallucination_rate=0.20,
                confidence=0.5,
            ),
        ]

        for p in seed_patterns:
            await self.save_pattern(p)

        logger.info("Seeded %d initial patterns", len(seed_patterns))
        return len(seed_patterns)
