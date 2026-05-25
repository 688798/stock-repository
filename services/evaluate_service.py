import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, probs, threshold: float | None = None) -> dict:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    up_probs = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs
    if threshold is None:
        preds = probs.argmax(axis=1) if probs.ndim == 2 else (up_probs >= 0.5).astype(int)
    else:
        preds = (up_probs >= float(threshold)).astype(int)
    try:
        auc = float(roc_auc_score(y_true, up_probs))
    except ValueError:
        auc = 0.0
    if not np.isfinite(auc):
        auc = 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision_score": float(precision_score(y_true, preds, zero_division=0)),
        "recall_score": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "auc_score": auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "confusion_matrix": json.dumps(confusion_matrix(y_true, preds).tolist(), ensure_ascii=False),
    }


def find_best_threshold(y_true, probs, objective: str = "balanced") -> float:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5

    up_probs = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs
    low = float(np.quantile(up_probs, 0.05))
    high = float(np.quantile(up_probs, 0.95))
    if np.isclose(low, high):
        candidates = np.asarray([0.5, low], dtype=float)
    else:
        candidates = np.unique(np.concatenate([np.linspace(low, high, 121), np.asarray([0.5])]))

    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        metrics = compute_metrics(y_true, np.column_stack([1 - up_probs, up_probs]), float(threshold))
        preds = (up_probs >= threshold).astype(int)
        positive_rate = float(preds.mean())
        diversity = min(positive_rate, 1.0 - positive_rate)
        true_positive_rate = float(np.mean(y_true == 1))
        rate_gap = abs(positive_rate - true_positive_rate)
        if objective == "accuracy":
            score = (
                0.55 * metrics["accuracy"]
                + 0.15 * metrics["f1_score"]
                + 0.20 * metrics["balanced_accuracy"]
                + 0.10 * metrics["auc_score"]
                + 0.05 * diversity
                - 0.15 * rate_gap
            )
        elif objective == "trend":
            score = (
                0.45 * metrics["accuracy"]
                + 0.20 * metrics["f1_score"]
                + 0.25 * metrics["balanced_accuracy"]
                + 0.10 * metrics["auc_score"]
                + 0.05 * diversity
                - 0.25 * rate_gap
            )
            if positive_rate < 0.10 or positive_rate > 0.90:
                score -= 0.15
        else:
            score = (
                0.30 * metrics["accuracy"]
                + 0.30 * metrics["f1_score"]
                + 0.25 * metrics["balanced_accuracy"]
                + 0.10 * metrics["auc_score"]
                + 0.05 * diversity
                - 0.08 * rate_gap
            )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def calibrate_binary_scores(up_probability: float, threshold: float) -> tuple[float, float]:
    p = float(np.clip(up_probability, 1e-6, 1 - 1e-6))
    t = float(np.clip(threshold, 1e-6, 1 - 1e-6))
    calibrated_odds = (p / (1 - p)) / (t / (1 - t))
    calibrated_up = calibrated_odds / (1 + calibrated_odds)
    calibrated_up = float(np.clip(calibrated_up, 0.0, 1.0))
    return calibrated_up, 1.0 - calibrated_up
