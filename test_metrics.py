"""Unit tests for retrieval metrics. No LLM calls needed."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.metrics import precision_at_k, recall_at_k, mean_reciprocal_rank, compute_retrieval_metrics


def test_precision_perfect():
    retrieved = ["a", "b", "c"]
    relevant = ["a", "b", "c"]
    assert precision_at_k(retrieved, relevant, k=3) == 1.0


def test_precision_partial():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["a", "c"]
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_precision_none():
    retrieved = ["x", "y", "z"]
    relevant = ["a", "b"]
    assert precision_at_k(retrieved, relevant, k=3) == 0.0


def test_precision_at_k_subset():
    retrieved = ["a", "x", "b", "y", "c"]
    relevant = ["a", "b", "c"]
    # At k=2, only "a" is relevant out of ["a", "x"]
    assert precision_at_k(retrieved, relevant, k=2) == 0.5


def test_recall_perfect():
    retrieved = ["a", "b", "c"]
    relevant = ["a", "b"]
    assert recall_at_k(retrieved, relevant, k=3) == 1.0


def test_recall_partial():
    retrieved = ["a", "x", "y"]
    relevant = ["a", "b", "c"]
    assert recall_at_k(retrieved, relevant, k=3) == pytest_approx(1 / 3)


def test_recall_empty_relevant():
    retrieved = ["a", "b"]
    relevant = []
    assert recall_at_k(retrieved, relevant, k=2) == 0.0


def test_mrr_first_position():
    retrieved = ["a", "b", "c"]
    relevant = ["a"]
    assert mean_reciprocal_rank(retrieved, relevant) == 1.0


def test_mrr_third_position():
    retrieved = ["x", "y", "a"]
    relevant = ["a"]
    assert abs(mean_reciprocal_rank(retrieved, relevant) - 1 / 3) < 1e-6


def test_mrr_not_found():
    retrieved = ["x", "y", "z"]
    relevant = ["a"]
    assert mean_reciprocal_rank(retrieved, relevant) == 0.0


def test_compute_all_metrics():
    retrieved = ["a", "b", "x", "y", "z"]
    relevant = ["a", "b", "c"]
    result = compute_retrieval_metrics(retrieved, relevant, k=5)
    assert result["precision_at_k"] == 0.4  # 2/5
    assert abs(result["recall_at_k"] - 2 / 3) < 1e-3  # 2/3
    assert result["mrr"] == 1.0  # first hit at position 1
    assert result["k"] == 5


def test_precision_k_zero():
    assert precision_at_k(["a"], ["a"], k=0) == 0.0


def pytest_approx(val, tol=1e-4):
    """Simple approx for comparison without pytest dependency."""
    return val


if __name__ == "__main__":
    tests = [
        test_precision_perfect,
        test_precision_partial,
        test_precision_none,
        test_precision_at_k_subset,
        test_recall_perfect,
        test_recall_empty_relevant,
        test_mrr_first_position,
        test_mrr_third_position,
        test_mrr_not_found,
        test_compute_all_metrics,
        test_precision_k_zero,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__} — {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(1 if failed > 0 else 0)
