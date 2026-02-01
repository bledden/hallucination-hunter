"""FastAPI application for Hallucination Hunter."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hallucination_hunter.config import config
from hallucination_hunter.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from hallucination_hunter.pipeline import HallucinationPipeline
from hallucination_hunter.store.pattern_store import PatternStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

store = PatternStore()
pipeline: HallucinationPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    # Startup
    await store.connect()
    seeded = await store.seed_initial_patterns()
    if seeded:
        logger.info("Seeded %d initial patterns", seeded)

    # Initialize Weave if configured
    if config.WANDB_API_KEY:
        try:
            import weave

            weave.init(config.WEAVE_PROJECT)
            logger.info("W&B Weave initialized: project=%s", config.WEAVE_PROJECT)
        except Exception as e:
            logger.warning("Failed to initialize Weave: %s", e)

    pipeline = HallucinationPipeline(store=store)
    logger.info("Hallucination Hunter pipeline ready")

    yield

    # Shutdown
    await store.close()


app = FastAPI(
    title="Hallucination Hunter",
    description="A self-improving agent that detects hallucinations in LLM outputs",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    count = await store.get_analysis_count()
    patterns = await store.get_all_patterns()
    return {
        "status": "ok",
        "analyses_processed": count,
        "patterns_loaded": len(patterns),
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(request: AnalysisRequest):
    """Analyze a (context, question, answer) triple for hallucinations."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        return await pipeline.analyze(request)
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(request: FeedbackRequest):
    """Submit ground truth feedback to trigger self-improvement."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        return await pipeline.process_feedback(request)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Feedback processing failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/improvement")
async def improvement_summary():
    """Get a summary of detection improvement over time."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    return await pipeline.get_improvement_summary()


@app.get("/patterns")
async def list_patterns():
    """List all learned hallucination patterns."""
    patterns = await store.get_all_patterns()
    return {
        "total": len(patterns),
        "patterns": [
            {
                "id": str(p.id),
                "description": p.description,
                "claim_type": p.claim_type.value,
                "condition": p.condition,
                "hallucination_rate": round(p.hallucination_rate, 3),
                "confidence": round(p.confidence, 3),
                "times_seen": p.times_seen,
                "times_correct": p.times_correct,
            }
            for p in sorted(patterns, key=lambda x: x.confidence, reverse=True)
        ],
    }


@app.get("/metrics")
async def strategy_metrics():
    """Get per-strategy detection metrics."""
    metrics = await store.get_all_metrics()
    return {
        "strategies": {
            m.strategy_name: {
                "precision": round(m.precision, 4),
                "recall": round(m.recall, 4),
                "f1": round(m.f1, 4),
                "true_positives": m.true_positives,
                "false_positives": m.false_positives,
                "true_negatives": m.true_negatives,
                "false_negatives": m.false_negatives,
                "total_evaluations": m.total_evaluations,
            }
            for m in metrics
        }
    }


@app.get("/demo-results")
async def demo_results():
    """Return saved demo benchmark results if available."""
    results_path = Path("data/demo_results.json")
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="No demo results yet. Run the demo first.")
    with open(results_path) as f:
        return json.load(f)


# Serve the frontend dashboard
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent.parent / "frontend"


@app.get("/")
async def serve_dashboard():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "Dashboard not found. Place frontend/index.html in the project root."}
