"""Macro F1 극대화를 위한 다중 클래스 확률 보정(Temperature Scaling) 및 승수(Multiplier) 사후 최적화기.

초소수 클래스(B=24명, A=162명) 과적합을 막기 위해 반드시 Nested Out-Of-Fold 방식으로
일반화 성능을 평가하며, 로그 스케일 정규화가 결합된 Coordinate Ascent 및 Fold 내부 온도 보정을 수행합니다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.evaluation.metrics import evaluate_predictions, evaluate_probabilities


def apply_multipliers(probs: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    """확률 행렬 (N, K)에 클래스별 승수 (K,)를 곱해 argmax 클래스 인덱스 반환."""
    scaled = probs * multipliers.reshape(1, -1)
    return np.argmax(scaled, axis=1)


def apply_temperature_scaling(probs: np.ndarray, temps: float | np.ndarray) -> np.ndarray:
    """확률 행렬 (N, K)의 log-prob을 온도(스칼라 또는 클래스별 벡터)로 나눠 softmax 재정규화."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    log_p = np.log(p)
    if np.ndim(temps) == 0:
        t = max(float(temps), 1e-3)
        scaled = log_p / t
    else:
        t_vec = np.clip(np.asarray(temps, dtype=np.float64), 1e-3, 20.0).reshape(1, -1)
        scaled = log_p / t_vec
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return (exp_s / np.sum(exp_s, axis=1, keepdims=True)).astype(np.float64)


def fit_temperature_scaling(
    probs: np.ndarray,
    y_true: np.ndarray,
    per_class: bool = False,
    reg_strength: float = 1e-4,
) -> np.ndarray:
    """NLL(Multi-class LogLoss)을 최소화하는 온도 파라미터 학습 (Fold Train 내부 전용)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    log_p = np.log(p)
    y_int = np.asarray(y_true, dtype=np.int32)
    n_samples, n_classes = log_p.shape
    row_idx = np.arange(n_samples)

    if not per_class:
        def nll_scalar(x: np.ndarray) -> float:
            t = float(np.exp(x[0]))
            s = log_p / t
            s -= np.max(s, axis=1, keepdims=True)
            lse = np.log(np.sum(np.exp(s), axis=1))
            nll = -float(np.mean(s[row_idx, y_int] - lse))
            return nll + reg_strength * float(x[0] ** 2)

        res = minimize(nll_scalar, np.array([0.0]), method="L-BFGS-B", bounds=[(-2.0, 2.0)])
        return np.array([float(np.exp(res.x[0]))], dtype=np.float64)

    def nll_vec(x: np.ndarray) -> float:
        t_vec = np.exp(x).reshape(1, -1)
        s = log_p / t_vec
        s -= np.max(s, axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(s), axis=1))
        nll = -float(np.mean(s[row_idx, y_int] - lse))
        return nll + reg_strength * float(np.sum(x**2))

    res = minimize(
        nll_vec,
        np.zeros(n_classes, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-1.5, 1.5)] * n_classes,
    )
    return np.exp(res.x).astype(np.float64)


def nested_temperature_calibrate(
    oof_probs: np.ndarray,
    test_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    per_class: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict Nested OOF 방식으로 모델 확률을 온도 보정 (이종 모델 앙상블 전 스케일 정렬)."""
    unique_folds = np.sort(np.unique(folds))
    cal_oof = np.zeros_like(oof_probs, dtype=np.float64)
    fold_temps: list[np.ndarray] = []

    for f in unique_folds:
        tr_m = folds != f
        va_m = folds == f
        t_f = fit_temperature_scaling(oof_probs[tr_m], y_true[tr_m], per_class=per_class)
        fold_temps.append(t_f)
        t_arg: float | np.ndarray = float(t_f[0]) if not per_class else t_f
        cal_oof[va_m] = apply_temperature_scaling(oof_probs[va_m], t_arg)

    stacked_t = np.vstack(fold_temps)
    geo_t = np.exp(np.mean(np.log(np.clip(stacked_t, 1e-3, 20.0)), axis=0))
    t_test_arg: float | np.ndarray = float(geo_t[0]) if not per_class else geo_t
    cal_test = apply_temperature_scaling(test_probs, t_test_arg)
    return cal_oof, cal_test, geo_t


def _fast_macro_f1_over_candidates(
    y_true: np.ndarray,
    other_best_cls: np.ndarray,
    other_max_val: np.ndarray,
    p_k: np.ndarray,
    k: int,
    cand_weights: np.ndarray,
    n_classes: int = 5,
) -> np.ndarray:
    """단일 클래스 k 승수 후보군 전체에 대해 정확히 동일한 Macro F1을 O(N log N + M) 벡터 연산으로 계산."""
    base_cm = np.bincount(
        y_true * n_classes + other_best_cls, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)

    valid_mask = p_k > 0.0
    if not np.any(valid_mask):
        tp = np.diag(base_cm).astype(np.float64)
        fp = base_cm.sum(axis=0).astype(np.float64) - tp
        fn = base_cm.sum(axis=1).astype(np.float64) - tp
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0.0, 2.0 * tp / denom, 0.0)
        return np.full(len(cand_weights), float(f1.mean()), dtype=np.float64)

    tau = other_max_val[valid_mask] / p_k[valid_mask]
    y_v = y_true[valid_mask]
    o_v = other_best_cls[valid_mask]

    order = np.argsort(tau, kind="mergesort")
    tau_sorted = tau[order]
    pair_idx = y_v[order] * n_classes + o_v[order]

    n_v = len(tau_sorted)
    one_hot = np.zeros((n_v + 1, n_classes * n_classes), dtype=np.int32)
    one_hot[np.arange(1, n_v + 1), pair_idx] = 1
    cum_transitions = np.cumsum(one_hot, axis=0)

    cut_indices = np.searchsorted(tau_sorted, cand_weights, side="left")
    trans = cum_transitions[cut_indices].reshape(-1, n_classes, n_classes)

    cm = base_cm[None, :, :] - trans
    switched_per_true = trans.sum(axis=2)
    cm[:, :, k] += switched_per_true

    tp = np.diagonal(cm, axis1=1, axis2=2).astype(np.float64)
    pred_sum = cm.sum(axis=1).astype(np.float64)
    true_sum = cm.sum(axis=2).astype(np.float64)
    denom = true_sum + pred_sum
    f1_per_cls = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0.0)
    return f1_per_cls.mean(axis=1)


def fit_class_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_rounds: int = 4,
    reg_strength: float = 1e-4,
) -> np.ndarray:
    """Coordinate Ascent로 Macro F1을 최대화하는 클래스 승수 (w_0..w_4, w_4=1.0 고정) 탐색."""
    n_classes = probs.shape[1]
    y_int = np.asarray(y_true, dtype=np.int32)
    weights = np.ones(n_classes, dtype=np.float64)
    labels = list(range(n_classes))

    tune_order = [1, 0, 2, 3]
    coarse_grid = np.geomspace(0.05, 1500.0, 320)

    for _ in range(n_rounds):
        for k in tune_order:
            other_cols = [c for c in labels if c != k]
            other_scaled = probs[:, other_cols] * weights[other_cols].reshape(1, -1)
            other_max_idx = np.argmax(other_scaled, axis=1)
            other_max_val = other_scaled[np.arange(len(probs)), other_max_idx]
            other_best_cls = np.array(other_cols, dtype=np.int32)[other_max_idx]

            p_k = probs[:, k]
            other_pen = float(np.sum(np.log(np.clip(weights[other_cols], 1e-3, 1e4)) ** 2))

            scores_c = _fast_macro_f1_over_candidates(
                y_int, other_best_cls, other_max_val, p_k, k, coarse_grid, n_classes
            )
            penalties_c = reg_strength * (other_pen + np.log(coarse_grid) ** 2)
            objs_c = scores_c - penalties_c
            best_idx_c = int(np.argmax(objs_c))
            best_w = float(coarse_grid[best_idx_c])
            best_obj = float(objs_c[best_idx_c])

            fine_grid = np.linspace(max(0.02, best_w * 0.65), min(2500.0, best_w * 1.45), 180)
            scores_f = _fast_macro_f1_over_candidates(
                y_int, other_best_cls, other_max_val, p_k, k, fine_grid, n_classes
            )
            penalties_f = reg_strength * (other_pen + np.log(fine_grid) ** 2)
            objs_f = scores_f - penalties_f
            best_idx_f = int(np.argmax(objs_f))
            if float(objs_f[best_idx_f]) > best_obj:
                best_w = float(fine_grid[best_idx_f])

            weights[k] = best_w

    return weights


def nested_oof_postprocess(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    n_rounds: int = 4,
    reg_strength: float = 2e-5,
) -> dict[str, Any]:
    """누수 없는 Nested Out-Of-Fold 방식으로 클래스 승수 최적화 및 일반화 성능 검증."""
    unique_folds = np.sort(np.unique(folds))
    nested_preds = np.zeros(len(y_true), dtype=np.int32)
    fold_weights: list[np.ndarray] = []

    for f in unique_folds:
        tr_mask = folds != f
        va_mask = folds == f
        w_f = fit_class_multipliers(
            oof_probs[tr_mask],
            y_true[tr_mask],
            n_rounds=n_rounds,
            reg_strength=reg_strength,
        )
        fold_weights.append(w_f)
        nested_preds[va_mask] = apply_multipliers(oof_probs[va_mask], w_f)

    stacked_w = np.vstack(fold_weights)
    log_w = np.log(np.clip(stacked_w, 1e-4, 1e4))
    geo_mean_weights = np.exp(np.mean(log_w, axis=0))
    geo_mean_weights = geo_mean_weights / geo_mean_weights[-1]
    weight_log_std = np.std(log_w, axis=0)

    raw_preds = np.argmax(oof_probs, axis=1)
    raw_metrics = evaluate_predictions(y_true, raw_preds)
    nested_metrics = evaluate_predictions(y_true, nested_preds)
    prob_metrics = evaluate_probabilities(y_true, oof_probs)

    return {
        "raw_metrics": raw_metrics,
        "nested_metrics": nested_metrics,
        "prob_metrics": prob_metrics,
        "fold_weights": stacked_w,
        "consensus_weights": geo_mean_weights,
        "weight_log_std": weight_log_std,
        "nested_preds": nested_preds,
    }
