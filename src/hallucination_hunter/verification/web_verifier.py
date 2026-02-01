"""Layer 2: Web Verification via Browserbase/Stagehand.

For high-confidence hallucination flags, verify claims against web sources.
Falls back to a simpler search-based approach if Browserbase is not configured.
"""

from __future__ import annotations

import json
import logging

import httpx
from openai import AsyncOpenAI

from hallucination_hunter.config import config, create_client
from hallucination_hunter.models.schemas import (
    ClaimSpan,
    DetectionSignal,
)

logger = logging.getLogger(__name__)

WEB_VERIFY_PROMPT = """You are a fact-checking assistant. Given a claim and web search results, determine if the claim is supported or contradicted by the evidence.

Claim: {claim}

Search results:
{search_results}

Respond with a JSON object:
{{
    "supported": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation",
    "sources": ["url1", "url2"]
}}"""


class WebVerifier:
    """Layer 2: Verifies flagged claims against web sources."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self._client = client or create_client()
        self._model = config.INFERENCE_MODEL
        self._browserbase_key = config.BROWSERBASE_API_KEY
        self._browserbase_project = config.BROWSERBASE_PROJECT_ID
        self._enabled = bool(self._browserbase_key and self._browserbase_project)

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    async def verify_claims(
        self, claims: list[ClaimSpan], existing_signals: list[DetectionSignal]
    ) -> list[DetectionSignal]:
        """
        Verify claims flagged as potentially hallucinated.
        Only verifies claims that were flagged by other layers to save cost.
        """
        if not claims:
            return []

        # Only verify claims that other layers flagged
        flagged_claims = self._get_flagged_claims(claims, existing_signals)
        if not flagged_claims:
            return []

        signals = []
        for claim in flagged_claims:
            signal = await self._verify_single_claim(claim)
            if signal:
                signals.append(signal)

        return signals

    def _get_flagged_claims(
        self, claims: list[ClaimSpan], signals: list[DetectionSignal]
    ) -> list[ClaimSpan]:
        """Get claims that were flagged as potentially hallucinated."""
        flagged_texts = {
            s.claim.text
            for s in signals
            if s.is_hallucinated and s.confidence >= 0.4
        }
        return [c for c in claims if c.text in flagged_texts]

    async def _verify_single_claim(self, claim: ClaimSpan) -> DetectionSignal | None:
        """Verify a single claim against web sources."""
        try:
            if self._enabled:
                search_results = await self._browserbase_search(claim.text)
            else:
                search_results = await self._fallback_search(claim.text)

            if not search_results:
                return None

            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": WEB_VERIFY_PROMPT.format(
                            claim=claim.text, search_results=search_results
                        ),
                    }
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
            result = json.loads(raw)

            return DetectionSignal(
                layer="web_verification",
                claim=claim,
                is_hallucinated=not result.get("supported", True),
                confidence=float(result.get("confidence", 0.5)),
                reasoning=result.get("reasoning", ""),
            )
        except Exception as e:
            logger.warning("Web verification failed for claim '%s': %s", claim.text[:50], e)
            return None

    async def _browserbase_search(self, query: str) -> str:
        """Use Browserbase to search and extract content."""
        try:
            async with httpx.AsyncClient() as client:
                # Create a session
                session_resp = await client.post(
                    "https://api.browserbase.com/v1/sessions",
                    headers={
                        "x-bb-api-key": self._browserbase_key,
                        "Content-Type": "application/json",
                    },
                    json={"projectId": self._browserbase_project},
                    timeout=30.0,
                )
                session_resp.raise_for_status()
                session = session_resp.json()
                session_id = session["id"]

                # Navigate to search
                search_url = f"https://www.google.com/search?q={query}"
                nav_resp = await client.post(
                    f"https://api.browserbase.com/v1/sessions/{session_id}/navigate",
                    headers={"x-bb-api-key": self._browserbase_key},
                    json={"url": search_url},
                    timeout=30.0,
                )

                # Get page content
                content_resp = await client.get(
                    f"https://api.browserbase.com/v1/sessions/{session_id}/text",
                    headers={"x-bb-api-key": self._browserbase_key},
                    timeout=30.0,
                )

                # Close session
                await client.delete(
                    f"https://api.browserbase.com/v1/sessions/{session_id}",
                    headers={"x-bb-api-key": self._browserbase_key},
                )

                if content_resp.status_code == 200:
                    return content_resp.text[:3000]

        except Exception as e:
            logger.warning("Browserbase search failed: %s", e)

        return await self._fallback_search(query)

    async def _fallback_search(self, query: str) -> str:
        """Fallback: use the LLM's knowledge as a rough verification source."""
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a fact-checking research assistant. "
                        "Provide what you know about the following claim, "
                        "including whether it's factually accurate. "
                        "Be honest about uncertainty."
                    ),
                },
                {"role": "user", "content": f"Fact check this claim: {query}"},
            ],
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""
