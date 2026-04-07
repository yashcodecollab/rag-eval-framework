#!/usr/bin/env python3
"""
Pretty-print evaluation results with color-coded pass/fail indicators.

Usage:
    python -m src.report --results results/eval_output.json
"""

import argparse
import json
import sys

from rich.console import Console
from rich.table import Table
from rich.panel import Panel


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def score_color(score: float, threshold: float = 4.0) -> str:
    if score >= threshold:
        return "[green]"
    elif score >= threshold - 1:
        return "[yellow]"
    return "[red]"


def metric_color(value: float, threshold: float = 0.7) -> str:
    if value >= threshold:
        return "[green]"
    elif value >= threshold - 0.2:
        return "[yellow]"
    return "[red]"


def main():
    parser = argparse.ArgumentParser(description="Display eval results")
    parser.add_argument("--results", required=True, help="Path to eval results JSON")
    args = parser.parse_args()

    data = load_results(args.results)
    console = Console()

    # Header
    meta = data["metadata"]
    console.print(Panel(
        f"Dataset: {meta['dataset']}\n"
        f"Timestamp: {meta['timestamp']}\n"
        f"Test Cases: {meta['num_test_cases']} | Top-K: {meta['top_k']} | "
        f"Generation Eval: {'Yes' if meta['generation_eval'] else 'No'}",
        title="RAG Evaluation Report",
        border_style="blue",
    ))

    # Summary table
    summary = data["summary"]
    ret = summary["retrieval"]

    summary_table = Table(title="Aggregate Metrics", show_header=True)
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Value", justify="right")
    summary_table.add_column("Status", justify="center")

    p = ret["avg_precision_at_k"]
    r = ret["avg_recall_at_k"]
    m = ret["avg_mrr"]

    summary_table.add_row("Precision@K", f"{p:.4f}", f"{metric_color(p)}{'PASS' if p >= 0.7 else 'FAIL'}[/]")
    summary_table.add_row("Recall@K", f"{r:.4f}", f"{metric_color(r, 0.8)}{'PASS' if r >= 0.8 else 'FAIL'}[/]")
    summary_table.add_row("MRR", f"{m:.4f}", f"{metric_color(m, 0.8)}{'PASS' if m >= 0.8 else 'FAIL'}[/]")

    if "generation" in summary:
        gen = summary["generation"]
        f_score = gen["avg_faithfulness"]
        r_score = gen["avg_relevance"]
        summary_table.add_row("Faithfulness", f"{f_score:.2f} / 5.0", f"{score_color(f_score)}{'PASS' if f_score >= 4.0 else 'FAIL'}[/]")
        summary_table.add_row("Relevance", f"{r_score:.2f} / 5.0", f"{score_color(r_score)}{'PASS' if r_score >= 4.0 else 'FAIL'}[/]")

    summary_table.add_row("Avg Latency", f"{summary['avg_latency_ms']:.0f}ms", "")
    console.print(summary_table)

    # Per-case detail table
    detail_table = Table(title="\nPer-Case Results", show_header=True, show_lines=True)
    detail_table.add_column("ID", style="dim", width=8)
    detail_table.add_column("Question", max_width=40)
    detail_table.add_column("P@K", justify="right", width=6)
    detail_table.add_column("R@K", justify="right", width=6)
    detail_table.add_column("MRR", justify="right", width=6)
    detail_table.add_column("Faith", justify="right", width=6)
    detail_table.add_column("Rel", justify="right", width=6)

    for r in data["results"]:
        rm = r["retrieval_metrics"]
        faith_str = f"{r['faithfulness']['score']}/5" if r.get("faithfulness") else "—"
        rel_str = f"{r['relevance']['score']}/5" if r.get("relevance") else "—"

        detail_table.add_row(
            r["test_case_id"],
            r["question"][:40],
            f"{rm['precision_at_k']:.2f}",
            f"{rm['recall_at_k']:.2f}",
            f"{rm['mrr']:.2f}",
            faith_str,
            rel_str,
        )

    console.print(detail_table)


if __name__ == "__main__":
    main()
