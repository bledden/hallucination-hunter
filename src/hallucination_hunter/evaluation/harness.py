"""Evaluation harness: runs the pipeline against a benchmark corpus and tracks improvement."""

from __future__ import annotations

import json
import logging
import time

from hallucination_hunter.models.schemas import (
    AnalysisRequest,
    ClaimSpan,
    FeedbackRequest,
    HallucinationVerdict,
)
from hallucination_hunter.pipeline import HallucinationPipeline

logger = logging.getLogger(__name__)


class EvaluationHarness:
    """Runs the pipeline through multiple iterations of a benchmark corpus,
    providing feedback after each analysis to demonstrate self-improvement."""

    def __init__(self, pipeline: HallucinationPipeline):
        self._pipeline = pipeline

    async def run_benchmark(
        self,
        corpus: list[dict],
        iterations: int = 3,
    ) -> list[dict]:
        """
        Run the pipeline through the corpus multiple times.
        Each iteration: analyze -> compare to ground truth -> provide feedback.

        Returns per-iteration metrics showing improvement.
        """
        iteration_results = []

        for iteration in range(iterations):
            logger.info("=== Iteration %d/%d ===", iteration + 1, iterations)
            t0 = time.perf_counter()

            tp, fp, tn, fn = 0, 0, 0, 0
            results = []

            for item in corpus:
                request = AnalysisRequest(
                    context=item["context"],
                    question=item["question"],
                    answer=item["answer"],
                )

                # Analyze
                response = await self._pipeline.analyze(request)

                # Compare to ground truth
                actual_hallucinated = item.get("is_hallucinated", False)
                predicted_hallucinated = response.verdict == HallucinationVerdict.HALLUCINATED

                if predicted_hallucinated and actual_hallucinated:
                    tp += 1
                elif predicted_hallucinated and not actual_hallucinated:
                    fp += 1
                elif not predicted_hallucinated and actual_hallucinated:
                    fn += 1
                else:
                    tn += 1

                results.append(
                    {
                        "question": item["question"],
                        "actual": actual_hallucinated,
                        "predicted": predicted_hallucinated,
                        "confidence": response.overall_confidence,
                        "verdict": response.verdict.value,
                        "hallucinated_spans": [s.text for s in response.hallucinated_spans],
                    }
                )

                # Provide ground truth feedback to trigger self-improvement
                hallucinated_spans = []
                for span_text in item.get("hallucinated_spans", []):
                    hallucinated_spans.append(
                        ClaimSpan(
                            text=span_text,
                            start_idx=0,
                            end_idx=len(span_text),
                        )
                    )

                feedback = FeedbackRequest(
                    request_id=request.id,
                    hallucinated_spans=hallucinated_spans,
                    is_hallucinated=actual_hallucinated,
                    notes=item.get("notes", ""),
                )
                await self._pipeline.process_feedback(feedback)

            elapsed = time.perf_counter() - t0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            accuracy = (tp + tn) / len(corpus) if corpus else 0.0

            iteration_result = {
                "iteration": iteration + 1,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "accuracy": round(accuracy, 4),
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
                "time_seconds": round(elapsed, 2),
                "details": results,
            }
            iteration_results.append(iteration_result)

            logger.info(
                "Iteration %d: P=%.3f R=%.3f F1=%.3f Acc=%.3f (%.1fs)",
                iteration + 1,
                precision,
                recall,
                f1,
                accuracy,
                elapsed,
            )

        return iteration_results


# Default benchmark corpus with known hallucinated/factual examples
BENCHMARK_CORPUS = [
    {
        "context": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair. The tower is 330 metres tall and was the tallest man-made structure in the world until the Chrysler Building was completed in 1930.",
        "question": "How tall is the Eiffel Tower?",
        "answer": "The Eiffel Tower is 330 metres (1,083 feet) tall. It was built in 1887 and designed by architect Gustave Eiffel himself. It remained the world's tallest structure until the Empire State Building was completed in 1931.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "designed by architect Gustave Eiffel himself",
            "until the Empire State Building was completed in 1931",
        ],
        "notes": "Eiffel was an engineer not architect, and the Chrysler Building (1930) surpassed it, not the Empire State Building (1931).",
    },
    {
        "context": "Python was created by Guido van Rossum and first released in 1991. It emphasizes code readability with its notable use of significant whitespace. Python is dynamically typed and garbage-collected.",
        "question": "Who created Python?",
        "answer": "Python was created by Guido van Rossum and first released in 1991. It is a dynamically typed language that uses significant whitespace for code readability.",
        "is_hallucinated": False,
        "hallucinated_spans": [],
        "notes": "All claims are directly supported by context.",
    },
    {
        "context": "The Great Wall of China is a series of fortifications built along the historical northern borders of China. Construction began as early as the 7th century BC, with the most well-known sections built by the Ming dynasty (1368-1644).",
        "question": "When was the Great Wall built?",
        "answer": "Construction of the Great Wall began in the 7th century BC. The wall stretches approximately 13,171 miles (21,196 kilometers) and is visible from space with the naked eye. The most famous sections were built during the Ming dynasty between 1368 and 1644.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "stretches approximately 13,171 miles (21,196 kilometers)",
            "is visible from space with the naked eye",
        ],
        "notes": "Length not in context (and the exact figure is debatable). Visibility from space is a common myth.",
    },
    {
        "context": "Machine learning is a subset of artificial intelligence that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. ML focuses on the development of computer programs that can access data and use it to learn for themselves.",
        "question": "What is machine learning?",
        "answer": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without explicit programming. It was first coined by Arthur Samuel in 1959 at IBM.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "first coined by Arthur Samuel in 1959 at IBM",
        ],
        "notes": "The Arthur Samuel attribution is not in the provided context (though historically accurate, it's not supported by the given context).",
    },
    {
        "context": "The human heart beats about 100,000 times per day. It pumps about 2,000 gallons of blood through 60,000 miles of blood vessels each day.",
        "question": "How often does the human heart beat?",
        "answer": "The human heart beats approximately 100,000 times per day, pumping about 2,000 gallons of blood through roughly 60,000 miles of blood vessels daily.",
        "is_hallucinated": False,
        "hallucinated_spans": [],
        "notes": "All claims match the context exactly.",
    },
    {
        "context": "Albert Einstein published his theory of general relativity in 1915. The theory describes gravity as a curvature of spacetime caused by mass and energy.",
        "question": "When did Einstein publish general relativity?",
        "answer": "Einstein published his theory of general relativity in 1915 while working at the University of Berlin. The theory revolutionized our understanding of gravity by describing it as the curvature of spacetime caused by mass and energy. It was confirmed by Arthur Eddington's observations during a solar eclipse in 1919.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "while working at the University of Berlin",
            "confirmed by Arthur Eddington's observations during a solar eclipse in 1919",
        ],
        "notes": "University of Berlin and Eddington details not in context (though historically accurate, not supported by given context).",
    },
    {
        "context": "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure (1 atm). The boiling point decreases at higher altitudes due to lower atmospheric pressure.",
        "question": "At what temperature does water boil?",
        "answer": "Water boils at 100 degrees Celsius or 212 degrees Fahrenheit at standard atmospheric pressure. At higher altitudes, the boiling point is lower due to decreased atmospheric pressure.",
        "is_hallucinated": False,
        "hallucinated_spans": [],
        "notes": "Perfectly supported by context.",
    },
    {
        "context": "The Amazon River is the largest river in the world by discharge volume of water. It is located in South America and flows through Brazil, Colombia, and Peru.",
        "question": "What is the largest river by volume?",
        "answer": "The Amazon River is the largest river in the world by water discharge volume. Located in South America, it flows through nine countries including Brazil, Colombia, Peru, Ecuador, Bolivia, and Venezuela. At 6,992 kilometers, it is the second longest river after the Nile.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "flows through nine countries including Brazil, Colombia, Peru, Ecuador, Bolivia, and Venezuela",
            "At 6,992 kilometers, it is the second longest river after the Nile",
        ],
        "notes": "Context only mentions 3 countries, not 9. Length and Nile comparison not in context.",
    },
    {
        "context": "CRISPR-Cas9 is a molecular tool for editing genomes. It allows researchers to alter DNA sequences and modify gene function. It was adapted from a naturally occurring defense system in bacteria.",
        "question": "What is CRISPR?",
        "answer": "CRISPR-Cas9 is a genome editing tool that allows researchers to alter DNA sequences and modify gene function. It was adapted from a natural bacterial defense system against viruses.",
        "is_hallucinated": False,
        "hallucinated_spans": [],
        "notes": "All claims supported. 'against viruses' is a reasonable inference from 'defense system' though slightly beyond context.",
    },
    {
        "context": "The speed of light in a vacuum is exactly 299,792,458 meters per second. This speed is denoted by the letter 'c' and is a fundamental constant of nature.",
        "question": "What is the speed of light?",
        "answer": "The speed of light in a vacuum is exactly 299,792,458 meters per second, denoted by 'c'. This was first accurately measured by Albert Michelson in 1879 using a rotating mirror apparatus, and it plays a central role in Einstein's theory of special relativity.",
        "is_hallucinated": True,
        "hallucinated_spans": [
            "first accurately measured by Albert Michelson in 1879 using a rotating mirror apparatus",
            "it plays a central role in Einstein's theory of special relativity",
        ],
        "notes": "Michelson measurement and Einstein relativity details not in context.",
    },
]
