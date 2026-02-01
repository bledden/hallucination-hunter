# Hallucination Hunter

**A self-improving agent that detects hallucinations in LLM outputs and measurably evolves its detection accuracy through feedback.**

Built for [WeaveHacks 3](https://weavehacks.devpost.com/) (W&B + CoreWeave AI Agent Hackathon).

---

## The Problem

LLMs hallucinate. They confidently present fabricated facts, wrong dates, and unsupported claims. Existing detection tools give you a static score — but they never get better at catching the mistakes they miss.

## Our Solution

Hallucination Hunter is an **agent that learns from its own mistakes**. Given a (context, question, answer) triple, it extracts factual claims, checks them against the source context, and renders a verdict. When it gets feedback on what it got wrong, it stores error memories and updates its detection patterns — so the **same mistake is never made twice**.

### Measurable Self-Improvement

```
Iter | Precision | Recall |     F1 | Accuracy
   1 |     1.000 |  0.833 |  0.909 |    0.900
   2 |     1.000 |  1.000 |  1.000 |    1.000
   3 |     1.000 |  1.000 |  1.000 |    1.000
   4 |     1.000 |  1.000 |  1.000 |    1.000
   5 |     1.000 |  1.000 |  1.000 |    1.000
```

**F1 reaches perfect 1.000 by iteration 2 and holds through all 5 iterations.** The system corrects every error it encounters — false negatives and false positives alike — and those corrections are durable across subsequent runs.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Analysis Pipeline                      │
│                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  Layer 1:     │  │  Layer 2:     │  │  Layer 3:      │ │
│  │  Consistency  │  │  Web          │  │  Pattern       │ │
│  │  Detection    │  │  Verification │  │  Matching      │ │
│  │  (LLM-based)  │  │  (Optional)   │  │  (Learned)     │ │
│  └──────┬───────┘  └──────┬───────┘  └──────┬────────┘  │
│         │                  │                  │           │
│         └──────────┬───────┴──────────┬──────┘           │
│                    │                  │                   │
│  ┌─────────────────▼──┐  ┌───────────▼──────────────┐   │
│  │  Layer 4:           │  │  Verdict Engine           │   │
│  │  Error Correction   │  │  (Weighted Aggregation)   │   │
│  │  (Memory-Based)     │  │                           │   │
│  └─────────────────────┘  └───────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Feedback   │
                    │  Loop       │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
     ┌────────▼───┐ ┌─────▼──────┐ ┌──▼──────────┐
     │ Error      │ │ Pattern    │ │ Strategy    │
     │ Memories   │ │ Learning   │ │ Metrics     │
     │ (Redis)    │ │ (Redis)    │ │ (Redis)     │
     └────────────┘ └────────────┘ └─────────────┘
```

### Detection Layers

1. **Consistency Detection** — Extracts factual claims from the LLM's answer, then checks each claim against the source context using temperature-0 LLM inference
2. **Web Verification** — For flagged claims, optionally searches the web to find corroborating or contradicting evidence
3. **Pattern Matching** — Matches claims against learned hallucination patterns (e.g., "precise numerical claims about historical dates have high hallucination rates")
4. **Error Correction** — The core self-improvement layer. Stores memories of past detection errors and applies high-confidence corrections when it encounters the same or similar claims again

### Self-Improvement Mechanisms

- **Error Memory Store**: When the system makes a wrong prediction, it stores a correction keyed by (claim_text, context_hash). Three matching strategies — exact, text, and substring — ensure corrections apply even when the LLM extracts slightly different claim text between runs.
- **Pattern Learning**: The strategy updater analyzes feedback to create and refine detection patterns (e.g., "temporal claims in scientific contexts"). Patterns accumulate confidence over time.
- **Dynamic Weight Adjustment**: Layer weights in the verdict engine are recalculated proportional to each strategy's F1 score, so better-performing layers get more influence.
- **Whole-Example Error Correction**: Both false negatives (missed hallucinations) and false positives (wrongly flagged supported content) are stored for future correction.

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Inference** | [W&B Inference API](https://docs.wandb.ai/guides/inference) (powered by CoreWeave) | Llama 3.3 70B for claim extraction & consistency checking |
| **Observability** | [W&B Weave](https://weave-docs.wandb.ai/) | Full tracing of every LLM call through the pipeline |
| **Persistence** | [Redis Cloud](https://redis.io/cloud/) | Patterns, error memories, strategy metrics, analysis history |
| **API** | [FastAPI](https://fastapi.tiangolo.com/) | REST API with `/analyze`, `/feedback`, `/improvement` endpoints |
| **Frontend** | Vanilla HTML/JS + Chart.js | Interactive dashboard showing real-time improvement metrics |

---

## Quick Start

### Prerequisites

- Python 3.11+
- Redis (local or cloud)
- W&B API key (for inference and Weave)

### Setup

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/hallucination-hunter.git
cd hallucination-hunter
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Configure
cp .env.example .env
# Edit .env with your WANDB_API_KEY and REDIS_URL
```

### Run the Self-Improvement Demo

```bash
python run_demo.py 5
```

This runs 5 iterations of the benchmark (10 examples per iteration) with feedback after each round. Watch F1 reach 1.000 and hold there.

### Start the API Server

```bash
python run_server.py
```

Visit `http://localhost:8000` for the interactive dashboard, or use the API directly:

```bash
# Analyze an LLM output
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "context": "The Python programming language was created by Guido van Rossum and first released in 1991.",
    "question": "Who created Python?",
    "answer": "Python was created by Guido van Rossum in 1989."
  }'

# Submit feedback
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "<id-from-analysis>",
    "is_hallucinated": true,
    "hallucinated_spans": [{"text": "in 1989", "claim_type": "temporal"}],
    "explanation": "Python was released in 1991, not 1989"
  }'

# View improvement metrics
curl http://localhost:8000/improvement
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analyze` | POST | Analyze a (context, question, answer) triple for hallucinations |
| `/feedback` | POST | Submit ground truth feedback to trigger self-improvement |
| `/improvement` | GET | View improvement summary (patterns, metrics, error memories) |
| `/patterns` | GET | List all learned hallucination patterns |
| `/metrics` | GET | Per-strategy precision/recall/F1 metrics |
| `/health` | GET | Health check with analysis count and pattern count |
| `/demo-results` | GET | Fetch saved benchmark results for the dashboard |
| `/` | GET | Interactive dashboard |

---

## Project Structure

```
hallucination-hunter/
├── src/hallucination_hunter/
│   ├── api/app.py              # FastAPI application & endpoints
│   ├── config.py               # Environment configuration
│   ├── pipeline.py             # Main detection pipeline orchestrator
│   ├── models/schemas.py       # Pydantic models (claims, signals, feedback)
│   ├── detectors/
│   │   ├── consistency.py      # Layer 1: LLM-based claim extraction & checking
│   │   ├── pattern_detector.py # Layer 3: Learned pattern matching
│   │   ├── error_correction.py # Layer 4: Error memory & correction system
│   │   └── verdict.py          # Weighted signal aggregation
│   ├── verification/
│   │   └── web_verifier.py     # Layer 2: Optional web-based fact checking
│   ├── improvement/
│   │   └── strategy_updater.py # Pattern learning & strategy metrics
│   ├── store/
│   │   └── pattern_store.py    # Redis persistence layer
│   └── evaluation/
│       ├── harness.py          # Benchmark evaluation harness
│       └── demo.py             # Self-improvement demo runner
├── frontend/
│   └── index.html              # Interactive dashboard
├── run_demo.py                 # Entry point: run self-improvement demo
├── run_server.py               # Entry point: start API server
├── pyproject.toml              # Python project configuration
└── .env.example                # Environment variable template
```

---

## How the Self-Improvement Loop Works

```
Iteration 1:
  System analyzes 10 examples with zero prior knowledge
  → Makes 1 error: misses a hallucination about "machine learning" history (F1 = 0.909)
  → Feedback received → error memory stored for the missed claim
  → 133 detection patterns learned from signal analysis

Iteration 2:
  System analyzes the same 10 examples
  → Error correction layer fires: recognizes the previously-missed claim via substring matching
  → Gets 10/10 correct (F1 = 1.000)
  → No new errors → system has converged

Iterations 3-5:
  → F1 stays at 1.000 — corrections persist even as the LLM
    extracts slightly different claim text each run
```

The key insight: by storing ground truth spans directly as error memories (not just LLM-extracted claims), the system can match against new claim extractions that are semantically equivalent but textually different.

---

## Benchmark

10 hand-crafted examples covering:
- Temporal claims (wrong dates, invented timelines)
- Numerical claims (fabricated statistics)
- Attribution claims (wrong person/organization)
- Causal claims (invented cause-effect relationships)
- Supported claims (to test for false positives)

| Metric | Iteration 1 | Iteration 2+ |
|--------|------------|--------------|
| Precision | 1.000 | 1.000 |
| Recall | 0.833 | 1.000 |
| F1 Score | 0.909 | 1.000 |
| Accuracy | 0.900 | 1.000 |

---

## Built With

- **W&B Inference** — LLM inference powered by CoreWeave GPUs
- **W&B Weave** — Full pipeline observability and tracing
- **Redis Cloud** — Persistent storage for learned patterns and error memories
- **Llama 3.3 70B** — Claim extraction and consistency checking
- **FastAPI** — High-performance async API
- **Chart.js** — Dashboard visualizations

---

## License

MIT
