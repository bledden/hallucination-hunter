"""Demo script: Runs the evaluation harness and shows self-improvement over iterations."""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from hallucination_hunter.config import config
from hallucination_hunter.evaluation.harness import BENCHMARK_CORPUS, EvaluationHarness
from hallucination_hunter.pipeline import HallucinationPipeline
from hallucination_hunter.store.pattern_store import PatternStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def run_demo(iterations: int = 3):
    """Run the full self-improvement demo."""
    print("\n" + "=" * 70)
    print("  HALLUCINATION HUNTER — Self-Improving Detection Demo")
    print("=" * 70 + "\n")

    # Initialize
    store = PatternStore()
    await store.connect()

    # Clear previous data for clean demo
    if store._redis:
        await store._redis.flushdb()

    seeded = await store.seed_initial_patterns()
    print(f"Seeded {seeded} initial detection patterns\n")

    # Initialize Weave if available
    if config.WANDB_API_KEY:
        try:
            import weave

            weave.init(config.WEAVE_PROJECT)
            print(f"W&B Weave tracking enabled: {config.WEAVE_PROJECT}\n")
        except Exception:
            pass

    pipeline = HallucinationPipeline(store=store, enable_web_verification=False)
    harness = EvaluationHarness(pipeline)

    print(f"Running {iterations} iterations over {len(BENCHMARK_CORPUS)} benchmark examples...")
    print(f"Each iteration: analyze -> compare to ground truth -> learn from feedback\n")

    results = await harness.run_benchmark(
        corpus=BENCHMARK_CORPUS,
        iterations=iterations,
    )

    # Print results
    print("\n" + "=" * 70)
    print("  RESULTS: Self-Improvement Over Iterations")
    print("=" * 70 + "\n")

    print(f"{'Iter':>4} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'Accuracy':>8} | {'Time':>6}")
    print("-" * 55)
    for r in results:
        print(
            f"{r['iteration']:>4} | {r['precision']:>9.3f} | {r['recall']:>6.3f} | "
            f"{r['f1']:>6.3f} | {r['accuracy']:>8.3f} | {r['time_seconds']:>5.1f}s"
        )

    # Show per-iteration details
    for r in results:
        errors = [d for d in r["details"] if d["actual"] != d["predicted"]]
        if errors:
            print(f"\n  Iteration {r['iteration']} errors:")
            for d in errors:
                label = "FP" if d["predicted"] and not d["actual"] else "FN"
                print(f"    [{label}] {d['question']} (conf={d['confidence']:.3f})")

    # Show improvement
    if len(results) >= 2:
        first = results[0]
        last = results[-1]
        f1_delta = last["f1"] - first["f1"]
        acc_delta = last["accuracy"] - first["accuracy"]
        print(f"\nImprovement from iteration 1 to {last['iteration']}:")
        print(f"  F1:       {first['f1']:.3f} -> {last['f1']:.3f} ({f1_delta:+.3f})")
        print(f"  Accuracy: {first['accuracy']:.3f} -> {last['accuracy']:.3f} ({acc_delta:+.3f})")

    # Show learned patterns
    summary = await pipeline.get_improvement_summary()
    print(f"\nLearned Patterns ({summary['total_patterns']} total, {summary['active_patterns']} active):")
    for p in summary["patterns"][:10]:
        print(
            f"  - [{p['claim_type']}] {p['description']} "
            f"(hal_rate={p['hallucination_rate']:.2f}, conf={p['confidence']:.2f}, "
            f"seen={p['times_seen']}x)"
        )

    print(f"\nError Memories: {summary.get('error_memories', 0)} stored corrections")

    print(f"\nStrategy Performance:")
    for name, m in summary["strategies"].items():
        print(
            f"  {name}: P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} (n={m['total_evaluations']})"
        )

    # Save results to file
    output_path = "data/demo_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {"iterations": results, "improvement_summary": summary},
            f,
            indent=2,
            default=str,
        )
    print(f"\nFull results saved to {output_path}")

    await store.close()
    return results


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    asyncio.run(run_demo(iterations))


if __name__ == "__main__":
    main()
