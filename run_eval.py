#!/usr/bin/env python3
"""
CLI entrypoint for running RAG evaluations.

Usage:
    python -m src.run_eval --dataset data/sample_eval_set.json
    python -m src.run_eval --dataset data/sample_eval_set.json --skip-generation
    python -m src.run_eval --dataset data/sample_eval_set.json --top-k 3
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .eval_engine import EvalEngine, TestCase
from .llm_judge import LLMJudge
from .rag_pipeline import SampleRAGPipeline


def load_eval_dataset(path: str) -> dict:
    """Load the evaluation dataset from JSON."""
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--dataset", required=True, help="Path to eval dataset JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--skip-generation", action="store_true", help="Skip LLM-as-judge eval (retrieval metrics only)")
    parser.add_argument("--output", default=None, help="Output path for results JSON")
    args = parser.parse_args()

    # Validate API key
    if not args.skip_generation and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable required for generation eval.")
        print("Set it with: export ANTHROPIC_API_KEY=your-key-here")
        print("Or use --skip-generation for retrieval metrics only.")
        sys.exit(1)

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset = load_eval_dataset(args.dataset)

    # Build test cases
    test_cases = [
        TestCase(
            id=tc["id"],
            question=tc["question"],
            expected_chunk_ids=tc["expected_chunk_ids"],
            reference_answer=tc["reference_answer"],
            metadata=tc.get("metadata", {}),
        )
        for tc in dataset["test_cases"]
    ]
    print(f"Loaded {len(test_cases)} test cases")

    # Initialize pipeline with the document corpus from the dataset
    pipeline = SampleRAGPipeline(documents=dataset.get("documents", []))
    print(f"Indexed {len(pipeline.chunks)} chunks from {len(dataset.get('documents', []))} documents")

    # Initialize judge
    judge = None if args.skip_generation else LLMJudge()

    # Run evaluation
    engine = EvalEngine(
        pipeline=pipeline,
        judge=judge,
        top_k=args.top_k,
        skip_generation_eval=args.skip_generation,
    )

    print(f"\nRunning evaluation (top_k={args.top_k})...")
    results = engine.run(test_cases)

    # Summarize
    summary = EvalEngine.summarize(results)

    # Build output
    output = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset": args.dataset,
            "top_k": args.top_k,
            "num_test_cases": len(test_cases),
            "generation_eval": not args.skip_generation,
        },
        "summary": summary,
        "results": [
            {
                "test_case_id": r.test_case_id,
                "question": r.question,
                "retrieved_chunk_ids": r.retrieved_chunk_ids,
                "generated_answer": r.generated_answer,
                "retrieval_metrics": r.retrieval_metrics,
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "latency_ms": r.latency_ms,
            }
            for r in results
        ],
    }

    # Save results
    output_path = args.output or "results/eval_output.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Print summary
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"\nTest cases: {summary['num_test_cases']}")
    print(f"\nRetrieval:")
    print(f"  Precision@{args.top_k}: {summary['retrieval']['avg_precision_at_k']}")
    print(f"  Recall@{args.top_k}:    {summary['retrieval']['avg_recall_at_k']}")
    print(f"  MRR:           {summary['retrieval']['avg_mrr']}")

    if "generation" in summary:
        print(f"\nGeneration:")
        print(f"  Avg Faithfulness: {summary['generation']['avg_faithfulness']} / 5.0")
        print(f"  Avg Relevance:    {summary['generation']['avg_relevance']} / 5.0")
        print(f"  Faith Pass Rate:  {summary['generation']['faithfulness_pass_rate']:.0%}")
        print(f"  Rel Pass Rate:    {summary['generation']['relevance_pass_rate']:.0%}")

    print(f"\nAvg Latency: {summary['avg_latency_ms']:.0f}ms")
    print("=" * 50)


if __name__ == "__main__":
    main()
