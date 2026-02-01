"""Configuration for Hallucination Hunter."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


class Config:
    # W&B Inference (OpenAI-compatible, powered by CoreWeave)
    WANDB_API_KEY: str = os.getenv("WANDB_API_KEY", "")
    INFERENCE_BASE_URL: str = os.getenv(
        "INFERENCE_BASE_URL", "https://api.inference.wandb.ai/v1"
    )
    INFERENCE_MODEL: str = os.getenv("INFERENCE_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
    WEAVE_PROJECT: str = os.getenv("WEAVE_PROJECT", "hallucination-hunter")

    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")

    BROWSERBASE_API_KEY: str = os.getenv("BROWSERBASE_API_KEY", "")
    BROWSERBASE_PROJECT_ID: str = os.getenv("BROWSERBASE_PROJECT_ID", "")

    # Detection thresholds
    CONSISTENCY_THRESHOLD: float = float(os.getenv("CONSISTENCY_THRESHOLD", "0.6"))
    PATTERN_THRESHOLD: float = float(os.getenv("PATTERN_THRESHOLD", "0.65"))
    WEB_VERIFICATION_THRESHOLD: float = float(os.getenv("WEB_VERIFICATION_THRESHOLD", "0.7"))

    # Self-improvement
    MIN_PATTERN_OBSERVATIONS: int = int(os.getenv("MIN_PATTERN_OBSERVATIONS", "2"))
    PATTERN_DECAY_RATE: float = float(os.getenv("PATTERN_DECAY_RATE", "0.95"))


config = Config()


def create_client() -> "AsyncOpenAI":
    """Create an AsyncOpenAI client pointing at W&B Inference."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        api_key=config.WANDB_API_KEY,
        base_url=config.INFERENCE_BASE_URL,
    )
