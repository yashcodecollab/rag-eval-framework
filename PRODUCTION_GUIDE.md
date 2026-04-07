# Production Integration Guide

How to integrate RAG evaluation into your CI/CD pipeline so quality regressions get caught before they reach users.

---

## The Problem

You change a prompt template, swap a model, update your chunking strategy, or retrain an embedding model — and you have no idea if you just made things better or worse until users complain. RAG pipelines have multiple failure modes and any component change can cascade.

## The Solution: Eval as a CI Gate

Run your eval suite on every change that touches the RAG pipeline. Fail the build if metrics drop below thresholds.

---

## GitHub Actions Example

```yaml
# .github/workflows/rag-eval.yml
name: RAG Evaluation

on:
  pull_request:
    paths:
      - 'prompts/**'
      - 'src/rag/**'
      - 'config/retrieval/**'
      - 'data/eval/**'

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Run retrieval eval (fast, no LLM calls)
        run: python -m src.run_eval --dataset data/eval_set.json --skip-generation

      - name: Run full eval (with LLM-as-judge)
        if: github.event.pull_request.labels.*.name == 'full-eval'
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        run: python -m src.run_eval --dataset data/eval_set.json

      - name: Check quality gates
        run: python scripts/check_gates.py results/eval_output.json
```

---

## Quality Gates Script

```python
# scripts/check_gates.py
import json
import sys

GATES = {
    "retrieval.avg_precision_at_k": 0.7,
    "retrieval.avg_recall_at_k": 0.8,
    "retrieval.avg_mrr": 0.8,
    "generation.avg_faithfulness": 4.0,
    "generation.avg_relevance": 4.0,
}

def check(results_path):
    with open(results_path) as f:
        data = json.load(f)

    summary = data["summary"]
    failures = []

    for gate, threshold in GATES.items():
        section, metric = gate.split(".")
        value = summary.get(section, {}).get(metric)
        if value is not None and value < threshold:
            failures.append(f"{gate}: {value} < {threshold}")

    if failures:
        print("QUALITY GATE FAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All quality gates passed.")

if __name__ == "__main__":
    check(sys.argv[1])
```

---

## Cost Management

LLM-as-judge calls cost money. Here's how to manage it:

**Two-tier eval strategy:**
1. **On every PR:** Run retrieval metrics only (`--skip-generation`). These are deterministic, free, and fast.
2. **On labeled PRs or nightly:** Run full eval with LLM-as-judge. Label your PR with `full-eval` to trigger it.

**Estimated costs per run (8 test cases, Claude Sonnet):**
- Retrieval only: $0 (no API calls)
- Full eval: ~$0.03 (16 judge calls × ~500 tokens each)
- Scale linearly with test case count

**For large eval sets (100+ cases):**
- Sample 20-30 cases per run
- Run full suite weekly
- Use cheaper models for judge calls during development

---

## Tracking Metrics Over Time

Store eval results in a time-series format to spot trends:

```python
# Append to a metrics log after each run
import csv
from datetime import datetime

def log_metrics(summary, commit_sha):
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "commit": commit_sha,
        "precision": summary["retrieval"]["avg_precision_at_k"],
        "recall": summary["retrieval"]["avg_recall_at_k"],
        "mrr": summary["retrieval"]["avg_mrr"],
    }
    if "generation" in summary:
        row["faithfulness"] = summary["generation"]["avg_faithfulness"]
        row["relevance"] = summary["generation"]["avg_relevance"]

    with open("metrics_log.csv", "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)
```

---

## When to Expand Your Eval Set

Add new test cases when:
- A production bug is found → add a regression test case for it
- You add a new document source → add coverage for that source
- Users report bad answers → turn the query into a test case
- You change chunking strategy → verify existing cases still pass

A good production eval set has 50-200 cases covering your critical query patterns.
