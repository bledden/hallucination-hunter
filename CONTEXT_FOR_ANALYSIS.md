# Hallucination Hunter - Context for Analysis

## What This Document Is

This is a complete briefing on the **Hallucination Hunter** project for an external model to analyze. The goal is an honest assessment of how this project stands as a hackathon submission, what its strengths and weaknesses are, and what (if anything) should change before submission.

---

## The Hackathon

**WeaveHacks 3** — W&B + CoreWeave AI Agent Hackathon
- Dates: January 31 - February 1, 2026 (submissions due Sunday Feb 1, 1:30 PM)
- Format: ~24-hour in-person hackathon, 60+ participants, 3-minute demo presentations
- Sponsors: W&B (Weights & Biases), CoreWeave, Redis, Browserbase, Vercel, Daily, Google Cloud, Composio, Marimo

### Prize Categories

- **Grand Prize** ($5,000 + credits)
- **Runner-Up** ($2,500 + credits)
- **Best Self-Improving Agent** ($1,000 + TRMNL e-ink frame) — **This is our target**
- Best Use of Weave ($1,000)
- Best Use of Redis ($500)
- Social Media Prize ($500)

### Judges (partial list)
- Vjeux (Meta) — values clean frontend demos
- Matthew Berman — impressive demo > technical depth, make it visual
- Talon Miller (Redis) — Redis integration for agent memory/caching
- George Cameron (Artificial Analysis) — benchmarking, measurable improvements
- Shadi Saba (CoreWeave) — ML infrastructure depth

---

## What Was Built

**Hallucination Hunter** is an agent that detects hallucinations in LLM outputs and learns from its mistakes. Given a (context, question, answer) triple, it extracts factual claims, checks them against the source context, and renders a verdict. When it receives feedback on errors, it stores error memories and updates detection patterns so the same mistake is never repeated.

### Architecture

4-layer detection pipeline:

1. **Consistency Detection (Layer 1)** — Uses Llama 3.3 70B via W&B Inference API to extract factual claims from the answer, then checks each claim against the source context at temperature=0. Produces per-claim signals (hallucinated/supported with confidence).

2. **Web Verification (Layer 2, optional)** — For flagged claims, can search the web to verify. Currently uses Browserbase. Not active in the demo.

3. **Pattern Matching (Layer 3)** — Matches claims against learned hallucination patterns stored in Redis. Patterns are things like "temporal claims about construction timelines are often inaccurate" or "short numerical claims without context support tend to be accurate." Patterns accumulate confidence as they're observed more.

4. **Error Correction (Layer 4)** — The core self-improvement mechanism. Stores memories of past detection errors keyed by (claim_text, context_hash). Three matching strategies: exact match (same text + same context), text match (same text, different context), and substring match (handles LLM claim extraction variability). When a match is found, produces a high-confidence correction signal.

**Verdict Engine** — Aggregates signals from all layers using weighted voting. Layer weights are dynamically adjusted proportional to each strategy's F1 score. Error correction signals with confidence >= 0.8 use a 70/30 override blend.

**Strategy Updater** — After each feedback cycle, analyzes signals to create/update detection patterns and per-strategy precision/recall/F1 metrics.

### Self-Improvement Mechanisms

The system improves through three complementary mechanisms:

1. **Error Memory Store**: When the system makes a wrong prediction (false positive or false negative), it stores a correction. For false negatives (missed hallucinations), it stores the ground truth hallucinated spans directly. For false positives (wrongly flagged supported content), it stores the wrongly-flagged claims with `was_hallucinated=False`. On future runs, these memories are matched via exact, text, or substring matching and produce override signals.

2. **Pattern Learning**: The strategy updater uses the LLM to analyze feedback and create/refine detection patterns. Over iterations, the system accumulates patterns like "numerical claims with high confidence at the consistency layer but incorrect detection at the pattern layer may indicate overfitting." These are stored in Redis.

3. **Dynamic Weight Adjustment**: Layer weights in the verdict engine shift proportional to each strategy's measured F1 score, giving more influence to better-performing layers.

### Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM Inference | W&B Inference API (Llama 3.3 70B), powered by CoreWeave |
| Observability | W&B Weave (full pipeline tracing) |
| Persistence | Redis Cloud (patterns, error memories, metrics, analyses) |
| API | FastAPI (REST endpoints: /analyze, /feedback, /improvement) |
| Frontend | Vanilla HTML/JS + Chart.js (dashboard) |

### Demo Results

10 hand-crafted benchmark examples (6 hallucinated, 4 supported) run through 5 iterations:

```
Iter | Precision | Recall |     F1 | Accuracy
   1 |     1.000 |  0.833 |  0.909 |    0.900
   2 |     1.000 |  1.000 |  1.000 |    1.000
   3 |     1.000 |  1.000 |  1.000 |    1.000
   4 |     1.000 |  1.000 |  1.000 |    1.000
   5 |     1.000 |  1.000 |  1.000 |    1.000
```

F1 reaches 1.000 by iteration 2 and holds through all 5 iterations. 133 detection patterns learned, 10 error memories stored.

### What the Dashboard Shows

- Hero banner: F1 start vs end, improvement delta, errors corrected, error memories count
- 5-stat row: Best F1, Precision, Recall, Patterns, Analyses
- Line chart: Precision/Recall/F1 over iterations
- Bar chart: Per-strategy F1 scores
- Per-iteration breakdown cards showing specific errors (FP/FN tagged) per iteration
- Learned patterns table (top 20, with type badges and confidence bars)
- "Try It" section at the bottom: text inputs for context/question/answer, analyze button, result display

### What the Dashboard Does NOT Show

- No way to submit feedback (corrections) through the UI
- No live self-improvement demo — the dashboard reads from pre-computed demo results
- The "Try It" section is buried at the bottom below all charts
- The API_BASE is hardcoded to port 8000

---

## The Core Tension

The project was originally conceived as targeting the **Best Self-Improving Agent** prize. The self-improvement mechanism genuinely works — F1 measurably improves and holds.

However, there is a framing/identity problem:

**As a "hallucination detection tool"**: It enters a crowded space (Galileo, Cleanlab, Patronus AI, vLLM HaluGate). The self-improvement is a differentiator, but the domain is not novel.

**As a "self-improving agent"**: The self-improvement story is real and demonstrable, but the system currently only improves on its own fixed 10-example benchmark. It's a proof-of-concept of the learning mechanism, not a production-ready tool.

**As a "product someone would use"**: The vision would be plugging it into a RAG pipeline to monitor and improve hallucination detection specific to your data/model/domain. The current implementation doesn't reach that — it's a closed-loop demo.

### Specific Concerns

1. **The benchmark is self-referential**: The system improves on the same 10 examples it was tested on. This demonstrates the mechanism works, but a skeptical judge might ask "does it generalize?"

2. **The demo is charts going up**: The 3-minute presentation is essentially "look at these metrics improve." For some judges (George Cameron, who values benchmarking), this may be compelling. For others (Matthew Berman, who wants visual wow), it may not be exciting enough.

3. **No interactive learning loop in the UI**: A judge can't walk up, trick the system, correct it, and then watch it learn in real-time through the browser. The learning happens through the API/CLI, and the dashboard is read-only for results.

4. **The improvement saturates quickly**: Going from 0.909 to 1.000 in one iteration is technically impressive but means there's no visible learning journey — it just jumps to perfect and stays there. A more gradual improvement curve might actually be more visually compelling.

5. **Starting F1 varies between runs**: Because the LLM is non-deterministic, iteration 1 sometimes starts at 0.600 (more dramatic improvement) and sometimes at 0.909 (less dramatic). The story changes depending on the run.

---

## What Exists Right Now

### Files

```
hallucination-hunter/
├── src/hallucination_hunter/
│   ├── api/app.py              # FastAPI with /analyze, /feedback, /improvement, /patterns, /metrics, /health, /demo-results, /
│   ├── config.py               # Environment config (WANDB_API_KEY, INFERENCE_MODEL, REDIS_URL)
│   ├── pipeline.py             # Main orchestrator: runs all 4 layers, processes feedback
│   ├── models/schemas.py       # Pydantic models: AnalysisRequest, AnalysisResponse, FeedbackRequest, ClaimSpan, DetectionSignal, ErrorMemory, etc.
│   ├── detectors/
│   │   ├── consistency.py      # Layer 1: LLM-based claim extraction + context checking
│   │   ├── pattern_detector.py # Layer 3: Match claims against Redis-stored patterns
│   │   ├── error_correction.py # Layer 4: Error memory matching (exact/text/substring)
│   │   └── verdict.py          # Weighted signal aggregation with dynamic weights + override blend
│   ├── verification/
│   │   └── web_verifier.py     # Layer 2: Browserbase web verification (optional)
│   ├── improvement/
│   │   └── strategy_updater.py # Pattern learning + strategy metrics + improvement summary
│   ├── store/
│   │   └── pattern_store.py    # Redis CRUD for patterns, metrics, analyses, error memories
│   └── evaluation/
│       ├── harness.py          # Benchmark harness + 10-example BENCHMARK_CORPUS
│       └── demo.py             # Demo runner: flushdb, seed patterns, run N iterations, print results, save JSON
├── frontend/
│   └── index.html              # Dashboard: hero banner, charts, iteration cards, patterns table, try-it section
├── run_demo.py                 # Entry: python run_demo.py [iterations]
├── run_server.py               # Entry: python run_server.py (uvicorn on port 8000)
├── pyproject.toml              # Python project config
├── .env.example                # WANDB_API_KEY, INFERENCE_MODEL, REDIS_URL, BROWSERBASE keys
└── README.md                   # Project README
```

### Git Status

- Single commit on `main`, pushed to `https://github.com/bledden/hallucination-hunter`
- Clean working tree

### Infrastructure

- Redis Cloud instance running (stores patterns, error memories, metrics)
- W&B API key configured (inference + Weave tracing)
- Python 3.14 venv with all dependencies installed
- Server can run on any port via uvicorn

---

## The Benchmark Examples (for reference)

10 examples, 6 hallucinated + 4 supported:

| # | Question | Hallucinated? | Error Types |
|---|----------|--------------|-------------|
| 1 | How tall is the Eiffel Tower? | Yes | Wrong attribution (architect vs engineer), wrong building (Empire State vs Chrysler), wrong year |
| 2 | Who created Python? | No | All supported |
| 3 | When was the Great Wall built? | Yes | Unsupported length stat, debunked myth (visible from space) |
| 4 | What is machine learning? | Yes | Attribution not in context (Arthur Samuel / 1959 / IBM) |
| 5 | How often does the human heart beat? | No | All supported |
| 6 | When did Einstein publish general relativity? | Yes | Details not in context (University of Berlin, Eddington eclipse) |
| 7 | At what temperature does water boil? | No | All supported |
| 8 | What is the largest river by volume? | Yes | Wrong country count, unsupported length/comparison |
| 9 | What is CRISPR? | No | All supported (minor inference) |
| 10 | What is the speed of light? | Yes | Details not in context (Michelson, Einstein relativity) |

---

## Questions for Analysis

1. **Is this project competitive for the "Best Self-Improving Agent" prize as-is?** What would a judge find compelling vs underwhelming?

2. **What is the strongest framing for a 3-minute demo?** How should this be presented — as a tool, a research demo, an agent showcase?

3. **What are the highest-impact improvements that could be made in the remaining time** (roughly 12-16 hours before submission)?

4. **Is the self-improvement mechanism genuine or is it just memorization?** How would you characterize what the error correction layer actually does? Is "self-improving" an accurate description, or is it closer to "caching corrections"?

5. **Should the project pivot, double down, or stay the course?** Given what exists, the time remaining, and the prize categories, what's the optimal strategy?

6. **What would make this a "wow" demo for judges?** What's missing that would make someone walk away saying "that was impressive"?
