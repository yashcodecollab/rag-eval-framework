"""
Eval Engine — orchestrates a full evaluation run.

Feeds test cases through the RAG pipeline, computes retrieval metrics,
runs LLM-as-judge scoring, and collects results.
"""

import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from .metrics import compute_retrieval_metrics
from .llm_judge import LLMJudge, JudgeResult
from .rag_pipeline import SampleRAGPipeline, Chunk


@dataclass
class TestCase:
    id: str
    question: str
    expected_chunk_ids: List[str]
    reference_answer: str
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    test_case_id: str
    question: str
    retrieved_chunk_ids: List[str]
    generated_answer: str
    retrieval_metrics: dict
    faithfulness: Optional[dict] = None
    relevance: Optional[dict] = None
    latency_ms: float = 0.0


class EvalEngine:
    """
    Runs evaluation across a set of test cases.

    Usage:
        engine = EvalEngine(pipeline=my_rag, judge=my_judge)
        results = engine.run(test_cases)
    """

    def __init__(
        self,
        pipeline: SampleRAGPipeline,
        judge: Optional[LLMJudge] = None,
        top_k: int = 5,
        skip_generation_eval: bool = False,
    ):
        self.pipeline = pipeline
        self.judge = judge
        self.top_k = top_k
        self.skip_generation_eval = skip_generation_eval

    def evaluate_single(self, test_case: TestCase) -> EvalResult:
        """Run a single test case through the pipeline and score it."""

        # Step 1: Retrieve
        start = time.time()
        retrieved_chunks: List[Chunk] = self.pipeline.retrieve(
            test_case.question, top_k=self.top_k
        )
        retrieved_ids = [c.chunk_id for c in retrieved_chunks]

        # Step 2: Generate
        generated_answer = self.pipeline.generate(
            test_case.question, retrieved_chunks
        )
        latency_ms = (time.time() - start) * 1000

        # Step 3: Retrieval metrics (deterministic, no LLM needed)
        retrieval_metrics = compute_retrieval_metrics(
            retrieved_ids, test_case.expected_chunk_ids, k=self.top_k
        )

        result = EvalResult(
            test_case_id=test_case.id,
            question=test_case.question,
            retrieved_chunk_ids=retrieved_ids,
            generated_answer=generated_answer,
            retrieval_metrics=retrieval_metrics,
            latency_ms=round(latency_ms, 2),
        )

        # Step 4: Generation quality (LLM-as-judge)
        if not self.skip_generation_eval and self.judge:
            context_text = "\n\n".join(c.text for c in retrieved_chunks)

            faith = self.judge.score_faithfulness(
                question=test_case.question,
                context=context_text,
                answer=generated_answer,
            )
            result.faithfulness = {
                "score": faith.score,
                "justification": faith.justification,
            }

            rel = self.judge.score_relevance(
                question=test_case.question,
                answer=generated_answer,
            )
            result.relevance = {
                "score": rel.score,
                "justification": rel.justification,
            }

        return result

    def run(self, test_cases: List[TestCase]) -> List[EvalResult]:
        """Run all test cases and return results."""
        results = []
        for i, tc in enumerate(test_cases):
            print(f"  [{i+1}/{len(test_cases)}] Evaluating: {tc.id}")
            result = self.evaluate_single(tc)
            results.append(result)
        return results

    @staticmethod
    def summarize(results: List[EvalResult]) -> dict:
        """Compute aggregate metrics across all test cases."""
        if not results:
            return {}

        avg_precision = sum(r.retrieval_metrics["precision_at_k"] for r in results) / len(results)
        avg_recall = sum(r.retrieval_metrics["recall_at_k"] for r in results) / len(results)
        avg_mrr = sum(r.retrieval_metrics["mrr"] for r in results) / len(results)
        avg_latency = sum(r.latency_ms for r in results) / len(results)

        summary = {
            "num_test_cases": len(results),
            "retrieval": {
                "avg_precision_at_k": round(avg_precision, 4),
                "avg_recall_at_k": round(avg_recall, 4),
                "avg_mrr": round(avg_mrr, 4),
            },
            "avg_latency_ms": round(avg_latency, 2),
        }

        # Generation metrics (if available)
        faith_scores = [r.faithfulness["score"] for r in results if r.faithfulness]
        rel_scores = [r.relevance["score"] for r in results if r.relevance]

        if faith_scores:
            summary["generation"] = {
                "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 2),
                "avg_relevance": round(sum(rel_scores) / len(rel_scores), 2),
                "faithfulness_pass_rate": round(
                    sum(1 for s in faith_scores if s >= 4) / len(faith_scores), 4
                ),
                "relevance_pass_rate": round(
                    sum(1 for s in rel_scores if s >= 4) / len(rel_scores), 4
                ),
            }

        return summary
