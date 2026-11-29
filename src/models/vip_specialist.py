"""계층적 VIP 부분집합({A, B, C}) 스페셜리스트 v1 & v2 (VIP-Native 무누수 피처 선택 + 10-Seed 배깅 + A-vs-B 직접 분류기).

수리적 근거 (Law of Total Probability):
  S = {A(0), B(1), C(2)} 일 때, c in S 에 대하여
  P(Y = c | x) = P(Y in S | x)_global * P(Y = c | Y in S, x)_vip_specialist

v2 핵심 고도화:
1. VIP-Native 무누수 피처 선택 (`select_vip_native_features`):
   - 전역 모델(D·E가 95%)의 Gain 대신 오직 각 Fold Train의 {A, B, C} 부분집합 내부에서
     (a) VIP 3-Class LightGBM Gain, (b) A-vs-{B,C} ROC-AUC, (c) B-vs-{A,C} & B-vs-A ROC-AUC를 결합해
     초소수 A(162명)·B(24명) 전용 판별 변수를 직접 발굴
2. Inner-CV 기반 정규화 반복수 결정 + 10-Seed 다중 모델 배깅:
   - 검증 폴드의 B가 4~5명뿐일 때 발생하는 Early Stopping 과적합 분산을 제거하고,
     얕은 트리(LGBM/CatBoost/XGB) + 강규제 L2 LogisticRegression(Quantile-Normal) 이종 결합으로 PR-AUC 극대화
3. Direct `A vs B` 스페셜리스트:
   - 고액 청구·평잔 고객이 A(일시불 프레스티지)인지 B(할부·CA·여신 헤비유저)인지 직접 판별하는 P(B | {A, B}, x) 추정
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
import xgboost as xgb

from src.evaluation.metrics import evaluate_probabilities, format_metrics_summary, format_prob_summary
from src.evaluation.postprocess import nested_oof_postprocess
from src.models.lgbm_trainer import fit_fold_smoothed_target_encoding, load_feature_matrix
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, get_recommended_cpu_threads, has_cuda_gpu


def prior_calibrated_binary_prob(weighted_prob: np.ndarray, true_prior: float, eff_prior: float) -> np.ndarray:
    """클래스 가중치가 적용된 이진 확률을 원래 모집단 사전확률 스케일로 베이즈 오즈 역보정."""
    p = np.clip(weighted_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    odds_ratio = (true_prior / max(1.0 - true_prior, 1e-7)) / (eff_prior / max(1.0 - eff_prior, 1e-7))
    cal_odds = (p / (1.0 - p)) * odds_ratio
    return cal_odds / (1.0 + cal_odds)


def _fast_univariate_auc_abs(x_mat: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """행렬 (N, F)의 모든 컬럼에 대한 |ROC-AUC - 0.5| 분리력을 벡터 계산 (결측은 중앙값/0 대체)."""
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    n_feats = x_mat.shape[1]
    if n_pos == 0 or n_neg == 0:
        return np.zeros(n_feats, dtype=np.float64)

    y_pos = y_bin == 1
    scores = np.zeros(n_feats, dtype=np.float64)
    # 17k 행 × ~3000 컬럼: 고속 컬럼별 랭크 AUC (tied ranks 근사 없이 sklearn과 동등 수준, 매우 빠름)
    for j in range(n_feats):
        col = np.nan_to_num(x_mat[:, j], nan=0.0, posinf=0.0, neginf=0.0)
        if col.max() == col.min():
            continue
        try:
            auc = float(roc_auc_score(y_pos, col))
            scores[j] = abs(auc - 0.5)
        except Exception:
            scores[j] = 0.0
    return scores


def select_vip_native_features(
    x_tr_vip: np.ndarray,
    y_tr_vip: np.ndarray,
    top_k: int = 450,
    seed: int = 42,
) -> np.ndarray:
    """오직 Fold Train의 VIP 집합({A,B,C}) 내부에서만 A·B 분리 특화 피처 상위 top_k개 무누수 선택."""
    n_feats = x_tr_vip.shape[1]
    if top_k >= n_feats:
        return np.arange(n_feats, dtype=np.int64)

    # 1) VIP 3-Class 경량 LGBM Gain
    lgb_sel = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "learning_rate": 0.05,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 4,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.30,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": get_recommended_cpu_threads(max_threads=16),
            "random_state": seed,
            "verbose": -1,
        },
        lgb.Dataset(x_tr_vip, label=y_tr_vip),
        num_boost_round=180,
    )
    vip_gain = lgb_sel.feature_importance(importance_type="gain")
    del lgb_sel

    # 2) 단변량 ROC-AUC 분리력 (A vs {B,C}, B vs {A,C}, B vs A)
    auc_a = _fast_univariate_auc_abs(x_tr_vip, (y_tr_vip == 0).astype(np.int32))
    auc_b = _fast_univariate_auc_abs(x_tr_vip, (y_tr_vip == 1).astype(np.int32))
    ab_mask = y_tr_vip <= 1
    auc_ab = _fast_univariate_auc_abs(x_tr_vip[ab_mask], (y_tr_vip[ab_mask] == 1).astype(np.int32))

    # 순위 기반(Rank-Normalized) 결합으로 스케일 왜곡 없이 B 전용 피처 최우선 보장
    def _rank_norm(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(v))
        return ranks

    combined = (
        0.35 * _rank_norm(vip_gain)
        + 0.25 * _rank_norm(auc_a)
        + 0.25 * _rank_norm(auc_b)
        + 0.15 * _rank_norm(auc_ab)
    )
    # B-vs-rest, B-vs-A, A-vs-rest 최상위 피처를 top_k 비례로 강제 보존하고 나머지는 combined 순위로 채움
    q_b = min(60, max(1, top_k // 5))
    q_ab = min(40, max(1, top_k // 6))
    q_a = min(60, max(1, top_k // 5))
    must_ordered: list[int] = []
    seen: set[int] = set()
    for arr in (
        np.argsort(auc_b)[::-1][:q_b],
        np.argsort(auc_a)[::-1][:q_a],
        np.argsort(auc_ab)[::-1][:q_ab],
        np.argsort(combined)[::-1],
    ):
        for idx in arr:
            ii = int(idx)
            if ii not in seen:
                seen.add(ii)
                must_ordered.append(ii)
            if len(must_ordered) >= top_k:
                break
        if len(must_ordered) >= top_k:
            break
    return np.sort(np.array(must_ordered[:top_k], dtype=np.int64))


def _fit_bagged_rare_binary(
    x_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    x_va_all: np.ndarray,
    x_te_all: np.ndarray,
    seed: int = 42,
    n_lgb_seeds: int = 5,
    n_cb_seeds: int = 3,
    n_xgb_seeds: int = 2,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """초소수 이진 분류기(B-vs-{A,C}, A-vs-{B,C}) 10-Seed Tree + L2 Logistic 배깅.

    검증셋 양성 표본(4~5명) Early Stopping 과적합을 피하기 위해
    학습 폴드 내부 Stratified 3-Fold CV로 최적 트리 수를 산정한 뒤 학습 폴드 전체에서 다중 시드 배깅합니다.
    """
    pi_true = float(y_tr_bin.mean())
    spw = float(np.sqrt((1.0 - pi_true) / max(pi_true, 1e-6)))
    eff_pi = (pi_true * spw) / (pi_true * spw + (1.0 - pi_true))
    n_threads = get_recommended_cpu_threads(max_threads=16)

    # Inner 3-Fold CV로 안전한 LGBM 반복수 추정 (Zero Validation Leakage)
    inner_iters: list[int] = []
    n_pos = int(y_tr_bin.sum())
    n_in_splits = min(3, max(2, n_pos))
    skf_in = StratifiedKFold(n_splits=n_in_splits, shuffle=True, random_state=seed)
    base_lgb_p = {
        "objective": "binary",
        "metric": "binary_logloss",
        "force_col_wise": True,
        "max_bin": 127,
        "learning_rate": 0.025,
        "num_leaves": 11 if n_pos < 40 else 19,
        "max_depth": 4 if n_pos < 40 else 5,
        "min_child_samples": 3 if n_pos < 40 else 5,
        "scale_pos_weight": spw,
        "subsample": 0.78,
        "subsample_freq": 1,
        "colsample_bytree": 0.25,
        "reg_alpha": 2.0,
        "reg_lambda": 12.0,
        "n_jobs": n_threads,
        "verbose": -1,
    }
    for inf_i, (itr, iva) in enumerate(skf_in.split(np.zeros(len(y_tr_bin)), y_tr_bin)):
        p_in = dict(base_lgb_p)
        p_in["random_state"] = seed + inf_i * 13
        dt = lgb.Dataset(x_tr[itr], label=y_tr_bin[itr], params=p_in, free_raw_data=True)
        dv = lgb.Dataset(x_tr[iva], label=y_tr_bin[iva], reference=dt, params=p_in, free_raw_data=True)
        m_in = lgb.train(p_in, dt, num_boost_round=600, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        inner_iters.append(max(40, int(m_in.best_iteration)))
        del dt, dv, m_in
    opt_lgb_iter = int(np.clip(round(float(np.median(inner_iters)) * 1.15), 60, 450))
    opt_cb_iter = int(np.clip(round(opt_lgb_iter * 1.4), 120, 650))
    opt_xgb_iter = int(np.clip(round(opt_lgb_iter * 1.05), 60, 450))

    va_preds: list[np.ndarray] = []
    te_preds: list[np.ndarray] = []

    # 1) Multi-Seed LGBM
    for s in range(n_lgb_seeds):
        p_s = dict(base_lgb_p)
        p_s["random_state"] = seed + s * 101
        dt = lgb.Dataset(x_tr, label=y_tr_bin, params=p_s, free_raw_data=True)
        m = lgb.train(p_s, dt, num_boost_round=opt_lgb_iter)
        va_preds.append(prior_calibrated_binary_prob(m.predict(x_va_all), pi_true, eff_pi))
        te_preds.append(prior_calibrated_binary_prob(m.predict(x_te_all), pi_true, eff_pi))
        del dt, m

    # 2) Multi-Seed CatBoost (대칭 트리 depth=4 정규화)
    for s in range(n_cb_seeds):
        cb = CatBoostClassifier(
            loss_function="Logloss",
            auto_class_weights="SqrtBalanced",
            iterations=opt_cb_iter,
            learning_rate=0.032,
            depth=4 if n_pos < 40 else 5,
            l2_leaf_reg=10.0,
            border_count=128,
            thread_count=n_threads,
            random_seed=seed + 500 + s * 73,
            verbose=False,
            allow_writing_files=False,
        )
        cb.fit(Pool(x_tr, label=y_tr_bin))
        va_preds.append(prior_calibrated_binary_prob(cb.predict_proba(x_va_all)[:, 1], pi_true, eff_pi))
        te_preds.append(prior_calibrated_binary_prob(cb.predict_proba(x_te_all)[:, 1], pi_true, eff_pi))
        del cb

    # 3) Multi-Seed XGBoost
    dev_str = "cuda" if (use_gpu and has_cuda_gpu()) else "cpu"
    dtr_x = xgb.DMatrix(x_tr, label=y_tr_bin)
    dva_x = xgb.DMatrix(x_va_all)
    dte_x = xgb.DMatrix(x_te_all)
    for s in range(n_xgb_seeds):
        xp = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": dev_str,
            "max_bin": 128,
            "learning_rate": 0.028,
            "max_depth": 4 if n_pos < 40 else 5,
            "min_child_weight": 0.5,
            "max_delta_step": 2.0,
            "scale_pos_weight": spw,
            "subsample": 0.78,
            "colsample_bytree": 0.25,
            "reg_alpha": 2.0,
            "reg_lambda": 12.0,
            "seed": seed + 900 + s * 59,
            "verbosity": 0,
        }
        mx = xgb.train(xp, dtr_x, num_boost_round=opt_xgb_iter)
        va_preds.append(prior_calibrated_binary_prob(mx.predict(dva_x), pi_true, eff_pi))
        te_preds.append(prior_calibrated_binary_prob(mx.predict(dte_x), pi_true, eff_pi))
        del mx
    del dtr_x, dva_x, dte_x

    # 4) 강규제 L2 LogisticRegression (Quantile-Normal 입력 — n_pos=19 초극소수에서 저분산 선형 보완)
    def _clean(a: np.ndarray) -> np.ndarray:
        c = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(c) * np.log1p(np.abs(c))

    qt = QuantileTransformer(
        n_quantiles=min(500, len(x_tr)),
        output_distribution="normal",
        random_state=seed,
    )
    x_tr_q = np.clip(qt.fit_transform(_clean(x_tr)), -5.0, 5.0)
    x_va_q = np.clip(qt.transform(_clean(x_va_all)), -5.0, 5.0)
    x_te_q = np.clip(qt.transform(_clean(x_te_all)), -5.0, 5.0)

    lr_cls = LogisticRegression(
        C=0.05 if n_pos < 40 else 0.12,
        class_weight={0: 1.0, 1: spw},
        max_iter=500,
        random_state=seed,
    )
    lr_cls.fit(x_tr_q, y_tr_bin)
    lr_va = prior_calibrated_binary_prob(lr_cls.predict_proba(x_va_q)[:, 1], pi_true, eff_pi)
    lr_te = prior_calibrated_binary_prob(lr_cls.predict_proba(x_te_q)[:, 1], pi_true, eff_pi)
    # 트리 앙상블 82% + 강규제 선형 모델 18%
    tree_va = np.mean(va_preds, axis=0)
    tree_te = np.mean(te_preds, axis=0)
    del x_tr_q, x_va_q, x_te_q, lr_cls
    return (0.82 * tree_va + 0.18 * lr_va), (0.82 * tree_te + 0.18 * lr_te)


def _fit_direct_ab_specialist(
    x_tr_ab: np.ndarray,
    y_tr_b: np.ndarray,
    x_va_all: np.ndarray,
    x_te_all: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct {A, B} (~149명: A 130 vs B 19) 직접 분류기: P(B | Y in {A, B}, x) 추정."""
    pi_b = float(y_tr_b.mean())
    spw = float(np.sqrt((1.0 - pi_b) / max(pi_b, 1e-6)))
    eff_pi = (pi_b * spw) / (pi_b * spw + (1.0 - pi_b))

    # {A, B} 전용 상위 80개 고판별 피처만 추출하여 소표본(149명) 차원의 저주 차단
    aucs = _fast_univariate_auc_abs(x_tr_ab, y_tr_b)
    top_ab = np.sort(np.argsort(aucs)[::-1][: min(80, x_tr_ab.shape[1])])

    xt = x_tr_ab[:, top_ab]
    xv = x_va_all[:, top_ab]
    xe = x_te_all[:, top_ab]

    def _clean(a: np.ndarray) -> np.ndarray:
        c = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(c) * np.log1p(np.abs(c))

    qt = QuantileTransformer(n_quantiles=min(80, len(xt)), output_distribution="normal", random_state=seed)
    xt_q = np.clip(qt.fit_transform(_clean(xt)), -4.0, 4.0)
    xv_q = np.clip(qt.transform(_clean(xv)), -4.0, 4.0)
    xe_q = np.clip(qt.transform(_clean(xe)), -4.0, 4.0)

    # 1) 강한 L2 LogisticRegression (소표본 A vs B에서 매우 안정적)
    lr = LogisticRegression(C=0.08, class_weight={0: 1.0, 1: spw}, max_iter=500, random_state=seed)
    lr.fit(xt_q, y_tr_b)
    p_va_lr = prior_calibrated_binary_prob(lr.predict_proba(xv_q)[:, 1], pi_b, eff_pi)
    p_te_lr = prior_calibrated_binary_prob(lr.predict_proba(xe_q)[:, 1], pi_b, eff_pi)

    # 2) 초경량 대칭 CatBoost depth=3 (3-seed 배깅)
    p_va_cb = np.zeros(len(xv), dtype=np.float64)
    p_te_cb = np.zeros(len(xe), dtype=np.float64)
    for s in range(3):
        cb = CatBoostClassifier(
            loss_function="Logloss",
            auto_class_weights="SqrtBalanced",
            iterations=160,
            learning_rate=0.03,
            depth=3,
            l2_leaf_reg=15.0,
            random_seed=seed + s * 37,
            verbose=False,
            allow_writing_files=False,
        )
        cb.fit(Pool(xt, label=y_tr_b))
        p_va_cb += prior_calibrated_binary_prob(cb.predict_proba(xv)[:, 1], pi_b, eff_pi) / 3.0
        p_te_cb += prior_calibrated_binary_prob(cb.predict_proba(xe)[:, 1], pi_b, eff_pi) / 3.0
        del cb

    return (0.45 * p_va_lr + 0.55 * p_va_cb), (0.45 * p_te_lr + 0.55 * p_te_cb)


def train_vip_specialist_v2_cv(
    exp_id: str = "exp_014",
    train_paths: list[Path] | None = None,
    test_paths: list[Path] | None = None,
    base_global_exp_id: str = "exp_009",
    top_k_vip_features: int = 450,
    cat_cols_for_te: list[str] | None = None,
    vip_blend_alpha: float = 0.65,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """VIP-Native 피처 선택 + 10-Seed 배깅 VIP 스페셜리스트 v2 (3-Class + Rare-Binary + Direct A-vs-B)."""
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / exp_id
    oof_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if train_paths is None:
        train_paths = [
            processed_dir / "train_base.parquet",
            processed_dir / "train_fg001_time.parquet",
            processed_dir / "train_fg002_ratio.parquet",
            processed_dir / "train_fg003_vip_traj.parquet",
        ]
    if test_paths is None:
        test_paths = [
            processed_dir / "test_base.parquet",
            processed_dir / "test_fg001_time.parquet",
            processed_dir / "test_fg002_ratio.parquet",
            processed_dir / "test_fg003_vip_traj.parquet",
        ]

    folds_df = pd.read_parquet(processed_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    global_oof = np.load(oof_dir / f"{base_global_exp_id}_oof.npy").astype(np.float64)
    global_test = np.load(oof_dir / f"{base_global_exp_id}_test.npy").astype(np.float64)

    x_all, feat_names = load_feature_matrix(train_paths)
    x_test, feat_names_te = load_feature_matrix(test_paths)
    assert feat_names == feat_names_te

    te_col_indices: list[int] = []
    if cat_cols_for_te:
        name_to_idx = {n: i for i, n in enumerate(feat_names)}
        te_col_indices = [name_to_idx[c] for c in cat_cols_for_te if c in name_to_idx]

    vip3_cond_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    vip3_cond_test = np.zeros((len(x_test), 3), dtype=np.float64)
    rare_bin_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    rare_bin_test = np.zeros((len(x_test), 3), dtype=np.float64)
    ab_direct_pB_oof = np.zeros(len(y_all), dtype=np.float64)
    ab_direct_pB_test = np.zeros(len(x_test), dtype=np.float64)

    n_threads = get_recommended_cpu_threads(max_threads=16)
    gpu_ok = use_gpu and has_cuda_gpu()

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]

        tr_vip_idx = tr_idx[y_all[tr_idx] <= 2]
        va_vip_mask = y_all[va_idx] <= 2
        va_vip_idx = va_idx[va_vip_mask]
        y_tr_vip = y_all[tr_vip_idx]
        y_va_vip = y_all[va_vip_idx]

        # 1) VIP-Native 무누수 피처 선택 (오직 tr_vip_idx 내부 데이터만 사용!)
        x_tr_vip_full = x_all[tr_vip_idx]
        sel_idx = select_vip_native_features(
            x_tr_vip_full,
            y_tr_vip,
            top_k=top_k_vip_features,
            seed=seed + fold_idx * 23,
        )
        np.save(artifacts_dir / f"vip_native_sel_fold{fold_idx}.npy", sel_idx)

        x_tr_vip = x_tr_vip_full[:, sel_idx]
        x_va_full = x_all[va_idx][:, sel_idx]
        x_te_full = x_test[:, sel_idx]
        del x_tr_vip_full

        if te_col_indices:
            tr_te, va_te, te_te = fit_fold_smoothed_target_encoding(
                x_all[tr_vip_idx][:, te_col_indices],
                y_tr_vip,
                x_all[va_idx][:, te_col_indices],
                x_test[:, te_col_indices],
                smoothing=15.0,
                seed=seed + fold_idx * 31,
            )
            x_tr_vip = np.hstack([x_tr_vip, tr_te])
            x_va_full = np.hstack([x_va_full, va_te])
            x_te_full = np.hstack([x_te_full, te_te])
            del tr_te, va_te, te_te

        x_va_vip = x_va_full[va_vip_mask]

        # 2) Module A: VIP 3-Class Multi-Seed (LGBM 3s + CatBoost 2s + XGBoost-GPU 2s)
        p3_va_acc = np.zeros((len(va_idx), 3), dtype=np.float64)
        p3_te_acc = np.zeros((len(x_test), 3), dtype=np.float64)

        for s in range(3):
            lgb_p = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "force_col_wise": True,
                "max_bin": 127,
                "learning_rate": 0.025,
                "num_leaves": 27,
                "max_depth": 6,
                "min_child_samples": 4,
                "subsample": 0.80,
                "subsample_freq": 1,
                "colsample_bytree": 0.32,
                "reg_alpha": 1.5,
                "reg_lambda": 7.0,
                "n_jobs": n_threads,
                "random_state": seed + fold_idx * 17 + s * 101,
                "verbose": -1,
            }
            dl_tr = lgb.Dataset(x_tr_vip, label=y_tr_vip, params=lgb_p, free_raw_data=True)
            dl_va = lgb.Dataset(x_va_vip, label=y_va_vip, reference=dl_tr, params=lgb_p, free_raw_data=True)
            m_l = lgb.train(lgb_p, dl_tr, num_boost_round=1400, valid_sets=[dl_va], callbacks=[lgb.early_stopping(90, verbose=False)])
            p3_va_acc += 0.38 * (m_l.predict(x_va_full, num_iteration=m_l.best_iteration) / 3.0)
            p3_te_acc += 0.38 * (m_l.predict(x_te_full, num_iteration=m_l.best_iteration) / 3.0)
            del dl_tr, dl_va, m_l

        for s in range(2):
            cb_p: dict[str, Any] = {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "iterations": 1500,
                "learning_rate": 0.035,
                "depth": 5,
                "l2_leaf_reg": 7.0,
                "random_strength": 1.2,
                "border_count": 128,
                "random_seed": seed + fold_idx * 19 + s * 83,
                "early_stopping_rounds": 90,
                "verbose": False,
                "allow_writing_files": False,
                "thread_count": n_threads,
            }
            m_cb = CatBoostClassifier(**cb_p)
            m_cb.fit(Pool(x_tr_vip, label=y_tr_vip), eval_set=Pool(x_va_vip, label=y_va_vip), use_best_model=True)
            p3_va_acc += 0.32 * (m_cb.predict_proba(x_va_full) / 2.0)
            p3_te_acc += 0.32 * (m_cb.predict_proba(x_te_full) / 2.0)
            del m_cb

        dx_tr = xgb.DMatrix(x_tr_vip, label=y_tr_vip)
        dx_va_vip = xgb.DMatrix(x_va_vip, label=y_va_vip)
        dx_va_all = xgb.DMatrix(x_va_full)
        dx_te_all = xgb.DMatrix(x_te_full)
        for s in range(2):
            xgb_p = {
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "device": "cuda" if gpu_ok else "cpu",
                "max_bin": 128,
                "learning_rate": 0.03,
                "max_depth": 5,
                "min_child_weight": 0.02,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.35,
                "reg_alpha": 1.5,
                "reg_lambda": 7.0,
                "seed": seed + fold_idx * 29 + s * 67,
                "verbosity": 0,
            }
            m_x = xgb.train(xgb_p, dx_tr, num_boost_round=1400, evals=[(dx_va_vip, "val")], early_stopping_rounds=90, verbose_eval=False)
            bit = int(m_x.best_iteration) + 1
            p3_va_acc += 0.30 * (m_x.predict(dx_va_all, iteration_range=(0, bit)) / 2.0)
            p3_te_acc += 0.30 * (m_x.predict(dx_te_all, iteration_range=(0, bit)) / 2.0)
            del m_x
        del dx_tr, dx_va_vip, dx_va_all, dx_te_all

        vip3_cond_oof[va_idx] = p3_va_acc
        vip3_cond_test += p3_te_acc / 5.0

        # 3) Module B: Inner-CV 10-Seed Bagged Rare Binary (B-vs-{A,C} & A-vs-{B,C})
        pb_va, pb_te = _fit_bagged_rare_binary(
            x_tr_vip, (y_tr_vip == 1).astype(np.int32), x_va_full, x_te_full, seed=seed + fold_idx * 41, use_gpu=gpu_ok
        )
        pa_va, pa_te = _fit_bagged_rare_binary(
            x_tr_vip, (y_tr_vip == 0).astype(np.int32), x_va_full, x_te_full, seed=seed + fold_idx * 53, use_gpu=gpu_ok
        )
        rem_va = np.clip(1.0 - pa_va - pb_va, 1e-5, 1.0)
        tot_va = pa_va + pb_va + rem_va
        rare_bin_oof[va_idx, 0] = pa_va / tot_va
        rare_bin_oof[va_idx, 1] = pb_va / tot_va
        rare_bin_oof[va_idx, 2] = rem_va / tot_va

        rem_te = np.clip(1.0 - pa_te - pb_te, 1e-5, 1.0)
        tot_te = pa_te + pb_te + rem_te
        rare_bin_test[:, 0] += (pa_te / tot_te) / 5.0
        rare_bin_test[:, 1] += (pb_te / tot_te) / 5.0
        rare_bin_test[:, 2] += (rem_te / tot_te) / 5.0

        # 4) Module C: Direct A-vs-B Specialist (P(B | {A, B}, x))
        ab_mask = y_tr_vip <= 1
        pB_va_dir, pB_te_dir = _fit_direct_ab_specialist(
            x_tr_vip[ab_mask], (y_tr_vip[ab_mask] == 1).astype(np.int32), x_va_full, x_te_full, seed=seed + fold_idx * 61
        )
        ab_direct_pB_oof[va_idx] = pB_va_dir
        ab_direct_pB_test += pB_te_dir / 5.0

        print(
            f"  [VIP-v2 Fold {fold_idx}] n_vip_tr={len(y_tr_vip):,} (A:{int((y_tr_vip==0).sum())}, B:{int((y_tr_vip==1).sum())}) | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del x_tr_vip, x_va_vip, x_va_full, x_te_full
        cleanup_gpu()

    del x_all, x_test
    cleanup_gpu()

    # 순수 조건부 아티팩트 저장 (Stage 2 Grand Ensemble v2에서 중복 없이 결합)
    np.save(artifacts_dir / "vip3_cond_oof.npy", vip3_cond_oof.astype(np.float32))
    np.save(artifacts_dir / "vip3_cond_test.npy", vip3_cond_test.astype(np.float32))
    np.save(artifacts_dir / "rare_bin_cond_oof.npy", rare_bin_oof.astype(np.float32))
    np.save(artifacts_dir / "rare_bin_cond_test.npy", rare_bin_test.astype(np.float32))
    np.save(artifacts_dir / "ab_direct_pB_oof.npy", ab_direct_pB_oof.astype(np.float32))
    np.save(artifacts_dir / "ab_direct_pB_test.npy", ab_direct_pB_test.astype(np.float32))

    # 단독 평가용 계층 결합: Global P(S) × (0.45*VIP3 + 0.30*RareBin + 0.25*GlobalCond) + A-vs-B 정제
    eps = 1e-9
    p_s_oof = np.clip(global_oof[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    p_s_test = np.clip(global_test[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    glob_cond_oof = global_oof[:, :3] / p_s_oof
    glob_cond_test = global_test[:, :3] / p_s_test

    def _fuse(g_c: np.ndarray, v3_c: np.ndarray, rb_c: np.ndarray, ab_pB: np.ndarray) -> np.ndarray:
        lg = (
            (1.0 - vip_blend_alpha) * np.log(np.clip(g_c, eps, 1.0))
            + (vip_blend_alpha * 0.60) * np.log(np.clip(v3_c, eps, 1.0))
            + (vip_blend_alpha * 0.40) * np.log(np.clip(rb_c, eps, 1.0))
        )
        c_prob = np.exp(lg - np.max(lg, axis=1, keepdims=True))
        c_prob /= np.sum(c_prob, axis=1, keepdims=True)
        # Direct A-vs-B 비율을 {A, B} 합 내부에서만 완만하게(25%) 보정
        p_ab = c_prob[:, 0] + c_prob[:, 1]
        cur_b_in_ab = np.clip(c_prob[:, 1] / np.clip(p_ab, eps, 1.0), eps, 1.0 - eps)
        new_b_in_ab = (cur_b_in_ab**0.75) * (np.clip(ab_pB, eps, 1.0 - eps) ** 0.25)
        new_a_in_ab = ((1.0 - cur_b_in_ab) ** 0.75) * (np.clip(1.0 - ab_pB, eps, 1.0 - eps) ** 0.25)
        norm_ab = new_a_in_ab + new_b_in_ab
        c_prob[:, 0] = p_ab * (new_a_in_ab / norm_ab)
        c_prob[:, 1] = p_ab * (new_b_in_ab / norm_ab)
        return c_prob

    hier_oof = global_oof.copy()
    hier_test = global_test.copy()
    hier_oof[:, :3] = p_s_oof * _fuse(glob_cond_oof, vip3_cond_oof, rare_bin_oof, ab_direct_pB_oof)
    hier_test[:, :3] = p_s_test * _fuse(glob_cond_test, vip3_cond_test, rare_bin_test, ab_direct_pB_test)

    oof_f32 = hier_oof.astype(np.float32)
    test_f32 = hier_test.astype(np.float32)
    oof_path = oof_dir / f"{exp_id}_oof.npy"
    test_path = oof_dir / f"{exp_id}_test.npy"
    np.save(oof_path, oof_f32)
    np.save(test_path, test_f32)

    post_res = nested_oof_postprocess(oof_f32, y_all, folds, n_rounds=4, reg_strength=2e-5)
    prob_res = evaluate_probabilities(y_all, oof_f32)
    print("\n" + "=" * 92)
    print(format_prob_summary(prob_res, prefix=f"{exp_id} VIP-v2 PROB OOF"))
    print(format_metrics_summary(post_res["raw_metrics"], prefix=f"{exp_id} RAW OOF"))
    print(format_metrics_summary(post_res["nested_metrics"], prefix=f"{exp_id} NESTED-POST OOF"))
    print("=" * 92)

    summary = {
        "exp_id": exp_id,
        "model_family": "VIP-Native Specialist v2 (VIP3 + 10-Seed Bagged RareBin + Direct A-vs-B)",
        "base_global_exp_id": base_global_exp_id,
        "top_k_vip_features": top_k_vip_features,
        "oof_logloss": prob_res["oof_logloss"],
        "class_pr_auc": prob_res["class_pr_auc"],
        "raw_macro_f1": post_res["raw_metrics"]["macro_f1"],
        "raw_class_f1": post_res["raw_metrics"]["class_f1"],
        "nested_macro_f1": post_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": post_res["nested_metrics"]["class_f1"],
        "nested_pred_counts": post_res["nested_metrics"]["pred_counts"],
        "consensus_weights": [float(x) for x in post_res["consensus_weights"]],
        "elapsed_sec": round(time.time() - t0, 1),
        "oof_path": str(oof_path.relative_to(resolve_path("."))),
        "test_path": str(test_path.relative_to(resolve_path("."))),
    }
    with (artifacts_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def train_vip_specialist_cv(
    exp_id: str,
    train_paths: list[Path],
    test_paths: list[Path],
    base_global_exp_id: str,
    ref_lgbm_exp_id: str,
    top_k_features: int = 650,
    cat_cols_for_te: list[str] | None = None,
    vip_blend_alpha: float = 0.65,
) -> dict[str, Any]:
    """기존 exp_004 호환 래퍼 (VIP-v2 구현으로 위임)."""
    return train_vip_specialist_v2_cv(
        exp_id=exp_id,
        train_paths=train_paths,
        test_paths=test_paths,
        base_global_exp_id=base_global_exp_id,
        top_k_vip_features=min(top_k_features, 500),
        cat_cols_for_te=cat_cols_for_te,
        vip_blend_alpha=vip_blend_alpha,
    )
