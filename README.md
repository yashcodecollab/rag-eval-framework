# RAG Eval Framework

A lightweight, production-ready evaluation framework for Retrieval-Augmented Generation pipelines. Measures what actually matters: **retrieval quality**, **answer faithfulness**, and **answer relevance** — with zero vendor lock-in.

Built for teams that ship RAG to production and need to know if it's working.

---

## Why This Exists

Most RAG tutorials end at "look, it answered my question!" — then teams deploy to production and discover their pipeline hallucinates on 30% of queries, retrieves irrelevant chunks, and nobody notices until a customer complains.

This framework gives you three things:

1. **Retrieval metrics** — Are you pulling the right chunks? (Precision\@K, Recall\@K, MRR)
2. **Faithfulness scoring** — Is the answer actually grounded in the retrieved context, or is the LLM making things up?
3. **Relevance scoring** — Does the generated answer actually address what was asked?

All evaluated against synthetic ground-truth data you control.

---

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Synthetic   │────▶│  RAG Pipeline │────▶│   Eval Engine   │
│  Test Data   │     │  (Your Code)  │     │                 │
└─────────────┘     └──────────────┘     │  • Retrieval    │
                                          │  • Faithfulness │
                                          │  • Relevance    │
                                          └────────┬────────┘
                                                   │
                                          ┌────────▼────────┐
                                          │  Eval Report    │
                                          │  (JSON + CLI)   │
                                          └─────────────────┘
```

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Set your LLM API key (used for LLM-as-judge scoring)

```bash
export ANTHROPIC_API_KEY=your-key-here
```

### 3. Run eval on the sample dataset

```bash
python src/run_eval.py --dataset data/sample_eval_set.json
```

### 4. View results

```bash
python src/report.py --results results/eval_output.json
```

---

## Project Structure

```
├── src/
│   ├── eval_engine.py        # Core evaluation logic
│   ├── metrics.py            # Retrieval metrics (Precision, Recall, MRR)
│   ├── llm_judge.py          # LLM-as-judge for faithfulness & relevance
│   ├── rag_pipeline.py       # Sample RAG pipeline (swap with yours)
│   ├── run_eval.py           # CLI entrypoint
│   └── report.py             # Results formatter
├── data/
│   └── sample_eval_set.json  # Synthetic eval dataset
├── tests/
│   └── test_metrics.py       # Unit tests for metrics
├── docs/
│   └── PRODUCTION_GUIDE.md   # How to integrate into CI/CD
├── requirements.txt
└── README.md
```

---

## The Eval Dataset Format

Each test case has a question, expected retrieval targets, and a reference answer:

```json
{
  "test_cases": [
    {
      "id": "tc_001",
      "question": "What is the maximum batch size for model training?",
      "expected_chunk_ids": ["doc_3_chunk_7", "doc_3_chunk_8"],
      "reference_answer": "The maximum batch size is 2048 samples per GPU...",
      "metadata": {"category": "technical", "difficulty": "easy"}
    }
  ]
}
```

---

## Metrics Explained

### Retrieval Metrics (Deterministic)

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Precision\@K | Of the K chunks retrieved, how many were relevant? | > 0.7 |
| Recall\@K | Of all relevant chunks, how many did we retrieve? | > 0.8 |
| MRR | How high is the first relevant chunk ranked? | > 0.8 |

### Generation Metrics (LLM-as-Judge)

| Metric | What It Measures | Scale |
|--------|-----------------|-------|
| Faithfulness | Is every claim in the answer supported by the context? | 1-5 |
| Relevance | Does the answer address the question asked? | 1-5 |

---

## Swapping In Your Own RAG Pipeline

Edit `src/rag_pipeline.py` or implement the `RAGPipeline` interface:

```python
class RAGPipeline:
    def retrieve(self, query: str, top_k: int = 5) -> List[Chunk]:
        """Return retrieved chunks with IDs and text."""
        ...

    def generate(self, query: str, context: List[Chunk]) -> str:
        """Generate an answer given query and context."""
        ...
```
---
## Sample Output

<img width="930" height="902" alt="image" src="https://github.com/user-attachments/assets/5787b642-d903-4f73-bd52-93568f3bdab7" />

---

## CI/CD Integration

See [docs/PRODUCTION_GUIDE.md](docs/PRODUCTION_GUIDE.md) for:
- Running evals as a GitHub Action on every prompt template change
- Setting quality gates (fail the build if faithfulness < 4.0)
- Tracking metric trends over time
- Cost management (batching eval runs)

---

## What This Is NOT

- Not a RAG framework (use LangChain, LlamaIndex, or raw API calls)
- Not a vector DB benchmark
- Not a leaderboard

It's a **testing harness**. Build your RAG however you want, then measure if it works.

---

## License

MIT — use it however you want.
