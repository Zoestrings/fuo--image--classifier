"""Model Evaluation Module.

Computes comprehensive machine learning metrics:
1. Accuracy, Precision, Recall, F1-Score (Macro, Micro, Weighted)
2. Confusion Matrix & Per-Class Performance
3. Classification Report
4. Inference Latency Benchmarking (P50, P95, P99 percentiles)
5. Out-of-Bag (OOB) Generalization Score
"""
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
    benchmark_latency: bool = True,
    n_latency_trials: int = 50
) -> Dict[str, Any]:
    """Computes comprehensive evaluation metrics on test dataset."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_mac = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weight = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    target_names = [str(c) for c in class_names] if class_names else None
    cm = confusion_matrix(y_test, y_pred).tolist()
    clf_report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    clf_report_text = classification_report(y_test, y_pred, target_names=target_names, zero_division=0)

    oob = None
    if hasattr(model, "oob_score_") and model.oob_score_ is not None:
        oob = float(round(model.oob_score_, 4))

    # Latency benchmarking
    latency_metrics = {}
    if benchmark_latency and len(X_test) > 0:
        sample_indices = np.random.choice(len(X_test), size=min(n_latency_trials, len(X_test)), replace=False)
        latencies = []
        for idx in sample_indices:
            vec = X_test[idx : idx + 1]
            t0 = time.perf_counter()
            model.predict_proba(vec) if hasattr(model, "predict_proba") else model.predict(vec)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        latency_metrics = {
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
            "p99_latency_ms": round(float(np.percentile(latencies, 99)), 3),
            "mean_latency_ms": round(float(np.mean(latencies)), 3),
            "throughput_predictions_per_sec": round(float(1000.0 / np.mean(latencies)), 1) if np.mean(latencies) > 0 else 0,
        }

    results = {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_macro": round(rec_macro, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_weight, 4),
        "oob_score": oob,
        "n_test_samples": len(y_test),
        "confusion_matrix": cm,
        "classification_report": clf_report,
        "classification_report_text": clf_report_text,
        "latency_benchmarks": latency_metrics,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    return results


def format_evaluation_markdown(results: Dict[str, Any], title: str = "Model Evaluation Report") -> str:
    """Formats the evaluation dictionary into a clean markdown report."""
    lat = results.get("latency_benchmarks", {})
    md = f"""# {title}

## Summary Metrics
- **Accuracy**: `{results.get('accuracy', 0.0) * 100:.2f}%`
- **F1-Score (Weighted)**: `{results.get('f1_weighted', 0.0):.4f}`
- **F1-Score (Macro)**: `{results.get('f1_macro', 0.0):.4f}`
- **Precision (Weighted)**: `{results.get('precision_weighted', 0.0):.4f}`
- **Recall (Weighted)**: `{results.get('recall_weighted', 0.0):.4f}`
- **Out-of-Bag (OOB) Score**: `{results.get('oob_score', 'N/A')}`
- **Test Samples**: `{results.get('n_test_samples')}`

## Latency & Throughput
- **P50 Latency**: `{lat.get('p50_latency_ms', 'N/A')} ms`
- **P95 Latency**: `{lat.get('p95_latency_ms', 'N/A')} ms`
- **Throughput**: `{lat.get('throughput_predictions_per_sec', 'N/A')} req/sec`

## Classification Report
```text
{results.get('classification_report_text', '')}
```
"""
    return md
