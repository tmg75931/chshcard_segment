"""대회 공식 평가지표(Macro F1-Score), 확률 품질(LogLoss/PR-AUC), 부트스트랩 유의성 검정 모듈."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from src.utils.config import CLASS_NAMES


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """정수 인코딩된 정답(0..4)과 예측(0..4)으로부터 전체 Macro F1 및 클래스별 지표 산출."""
    labels = list(range(len(CLASS_NAMES)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "macro_f1": macro_f1,
        "class_f1": {CLASS_NAMES[i]: float(per_f1[i]) for i in labels},
        "class_precision": {CLASS_NAMES[i]: float(per_prec[i]) for i in labels},
        "class_recall": {CLASS_NAMES[i]: float(per_rec[i]) for i in labels},
        "pred_counts": {CLASS_NAMES[i]: int((y_pred == i).sum()) for i in labels},
        "confusion_matrix": cm,
    }


def evaluate_probabilities(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """임계값 독립적(Threshold-Free) 확률 품질 지표: Multi-class LogLoss, Brier, 클래스별 PR-AUC."""
    n_classes = len(CLASS_NAMES)
    labels = list(range(n_classes))
    y_int = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)

    ll = float(log_loss(y_int, p, labels=labels))
    y_oh = np.eye(n_classes, dtype=np.float64)[y_int]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    pr_aucs: dict[str, float] = {}
    for c_idx, cname in enumerate(CLASS_NAMES):
        y_bin = (y_int == c_idx).astype(np.int32)
        if y_bin.sum() > 0:
            pr_aucs[cname] = float(average_precision_score(y_bin, p[:, c_idx]))
        else:
            pr_aucs[cname] = 0.0

    return {
        "oof_logloss": ll,
        "brier_score": brier,
        "class_pr_auc": pr_aucs,
        "macro_pr_auc": float(np.mean(list(pr_aucs.values()))),
    }


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """대응 표본 층화 부트스트랩으로 신규 모델이 기준선보다 우위일 확률 및 95% 신뢰구간 산출.

    클래스별(A..E) 혼동행렬 기여를 층화 리샘플링하여 초소수 B(24명)가 0건이 되는 왜곡을 방지합니다.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(CLASS_NAMES)
    y_int = np.asarray(y_true, dtype=np.int32)
    p_new = np.asarray(pred_new, dtype=np.int32)
    p_base = np.asarray(pred_base, dtype=np.int32)

    cls_indices = [np.where(y_int == c)[0] for c in range(n_classes)]
    scores_new = np.zeros(n_boot, dtype=np.float64)
    scores_base = np.zeros(n_boot, dtype=np.float64)

    def _cm_macro_f1(cm: np.ndarray) -> float:
        tp = np.diag(cm).astype(np.float64)
        denom = cm.sum(axis=0).astype(np.float64) + cm.sum(axis=1).astype(np.float64)
        f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0.0)
        return float(f1.mean())

    for b in range(n_boot):
        cm_n = np.zeros((n_classes, n_classes), dtype=np.int64)
        cm_b = np.zeros((n_classes, n_classes), dtype=np.int64)
        for c in range(n_classes):
            idx_c = cls_indices[c]
            if len(idx_c) == 0:
                continue
            sample_idx = idx_c[rng.integers(0, len(idx_c), size=len(idx_c))]
            cm_n[c] = np.bincount(p_new[sample_idx], minlength=n_classes)
            cm_b[c] = np.bincount(p_base[sample_idx], minlength=n_classes)
        scores_new[b] = _cm_macro_f1(cm_n)
        scores_base[b] = _cm_macro_f1(cm_b)

    diffs = scores_new - scores_base
    return {
        "n_boot": n_boot,
        "mean_new": float(scores_new.mean()),
        "mean_base": float(scores_base.mean()),
        "mean_diff": float(diffs.mean()),
        "ci95_new": [float(np.percentile(scores_new, 2.5)), float(np.percentile(scores_new, 97.5))],
        "ci95_diff": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_new_better": float(np.mean(diffs > 0.0)),
    }


def format_metrics_summary(metrics: dict[str, Any], prefix: str = "") -> str:
    f1s = metrics["class_f1"]
    f1_str = " / ".join(f"{k}:{f1s[k]:.4f}" for k in CLASS_NAMES)
    cnts = metrics["pred_counts"]
    cnt_str = " / ".join(f"{k}:{cnts[k]:,}" for k in CLASS_NAMES)
    title = f"[{prefix}] " if prefix else ""
    return (
        f"{title}Macro F1 = {metrics['macro_f1']:.5f} | "
        f"Class F1 ({f1_str}) | Pred Counts ({cnt_str})"
    )


def format_prob_summary(prob_metrics: dict[str, Any], prefix: str = "") -> str:
    prs = prob_metrics["class_pr_auc"]
    pr_str = " / ".join(f"{k}:{prs[k]:.4f}" for k in CLASS_NAMES)
    title = f"[{prefix}] " if prefix else ""
    return (
        f"{title}LogLoss = {prob_metrics['oof_logloss']:.5f} | "
        f"Brier = {prob_metrics['brier_score']:.5f} | PR-AUC ({pr_str})"
    )
