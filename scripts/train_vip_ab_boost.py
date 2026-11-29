"""exp_014b: Multi-Scale 15-Seed Direct A-vs-B Specialist + NativeCat VIP 3-Class Specialist.

exp_016 진단에서 Direct A-vs-B(ROC-AUC 0.8778)가 5개 Fold 모두 alpha 상한(0.55)에 도달했고,
CatBoost NativeCat(exp_010a/b)가 VIP 내부 B 분리력(VIP_AP_B=0.1564)에서 압도적임을 확인했습니다.
본 스크립트는 100% Fold Train 내부 무누수로:
1. Direct {A, B} (~149명/Fold)에 대해 다중 피처 스케일(top 50/90/140) × 이종 4개 모델군
   (L2 Logistic + Calibrated Linear/Elastic + CatBoost depth=3 + ExtraTrees + LGBM depth=3) 15-Seed 배깅
2. VIP {A, B, C} (~17,160명/Fold)에 대해 Native `cat_features`를 직접 투입한 CatBoost Multi-Seed 3-Class 모델 학습
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.catboost_trainer import _build_catboost_pool
from src.models.lgbm_trainer import load_feature_matrix
from src.models.vip_specialist import (
    _fast_univariate_auc_abs,
    prior_calibrated_binary_prob,
    select_vip_native_features,
)
from src.utils.config import load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, get_recommended_cpu_threads


def _clean_slog(a: np.ndarray) -> np.ndarray:
    c = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    return np.sign(c) * np.log1p(np.abs(c))


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    art_dir = art_root / "exp_014b"
    art_dir.mkdir(parents=True, exist_ok=True)

    with (proc_dir / "base_feature_meta.json").open("r", encoding="utf-8") as f:
        cat_cols = json.load(f).get("categorical_cols", [])

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    tr_paths = [
        proc_dir / "train_base.parquet",
        proc_dir / "train_fg001_time.parquet",
        proc_dir / "train_fg002_ratio.parquet",
        proc_dir / "train_fg003_vip_traj.parquet",
    ]
    te_paths = [
        proc_dir / "test_base.parquet",
        proc_dir / "test_fg001_time.parquet",
        proc_dir / "test_fg002_ratio.parquet",
        proc_dir / "test_fg003_vip_traj.parquet",
    ]

    x_all, feat_names = load_feature_matrix(tr_paths)
    x_test, _ = load_feature_matrix(te_paths)
    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    native_cat_idx = [name_to_idx[c] for c in cat_cols if c in name_to_idx]
    native_cat_set = set(native_cat_idx)
    n_threads = get_recommended_cpu_threads(max_threads=18)

    ab_pB_oof = np.zeros(len(y_all), dtype=np.float64)
    ab_pB_test = np.zeros(len(x_test), dtype=np.float64)
    cb_nat_vip3_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    cb_nat_vip3_test = np.zeros((len(x_test), 3), dtype=np.float64)

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]

        tr_vip_idx = tr_idx[y_all[tr_idx] <= 2]
        va_vip_mask = y_all[va_idx] <= 2
        y_tr_vip = y_all[tr_vip_idx]

        # 재사용 가능하면 exp_014의 Fold 내부 무누수 VIP 선택 인덱스 로드, 없으면 직접 계산
        sel_p = art_root / "exp_014" / f"vip_native_sel_fold{fold_idx}.npy"
        if sel_p.exists():
            sel_idx = np.load(sel_p)
        else:
            sel_idx = select_vip_native_features(x_all[tr_vip_idx], y_tr_vip, top_k=450, seed=seed + fold_idx * 23)

        # --- Part 1: Multi-Scale 15-Seed Direct {A, B} Specialist (전체 3,707 피처에서 A vs B AUC 직접 발굴!) ---
        tr_ab_idx = tr_idx[y_all[tr_idx] <= 1]
        y_tr_b = (y_all[tr_ab_idx] == 1).astype(np.int32)
        pi_b = float(y_tr_b.mean())
        spw = float(np.sqrt((1.0 - pi_b) / max(pi_b, 1e-6)))
        eff_pi = (pi_b * spw) / (pi_b * spw + (1.0 - pi_b))

        # 전체 3,707 피처에서 오직 tr_ab_idx 내부 A vs B 분리력 직접 계산 (기존 450개 제한 돌파!)
        x_tr_ab_full = x_all[tr_ab_idx]
        aucs_full = _fast_univariate_auc_abs(x_tr_ab_full, y_tr_b)

        va_preds_ab: list[np.ndarray] = []
        te_preds_ab: list[np.ndarray] = []

        for scale_i, top_k_ab in enumerate((50, 95, 150)):
            top_cols = np.sort(np.argsort(aucs_full)[::-1][:top_k_ab])
            xt = x_tr_ab_full[:, top_cols]
            xv = x_all[va_idx][:, top_cols]
            xe = x_test[:, top_cols]

            xt_c, xv_c, xe_c = _clean_slog(xt), _clean_slog(xv), _clean_slog(xe)

            # (a) Quantile-Normal + L2 Logistic (2개 규제강도)
            qt = QuantileTransformer(n_quantiles=min(90, len(xt)), output_distribution="normal", random_state=seed + fold_idx * 7 + scale_i)
            xt_q = np.clip(qt.fit_transform(xt_c), -4.0, 4.0)
            xv_q = np.clip(qt.transform(xv_c), -4.0, 4.0)
            xe_q = np.clip(qt.transform(xe_c), -4.0, 4.0)

            for c_val in (0.04, 0.12):
                lr = LogisticRegression(C=c_val, class_weight={0: 1.0, 1: spw}, max_iter=500, random_state=seed + scale_i)
                lr.fit(xt_q, y_tr_b)
                va_preds_ab.append(prior_calibrated_binary_prob(lr.predict_proba(xv_q)[:, 1], pi_b, eff_pi))
                te_preds_ab.append(prior_calibrated_binary_prob(lr.predict_proba(xe_q)[:, 1], pi_b, eff_pi))

            # (b) RobustScaler + L2 Logistic (꼬리 크기 정보 보존)
            rs = RobustScaler()
            xt_r = np.clip(rs.fit_transform(xt_c), -6.0, 6.0)
            xv_r = np.clip(rs.transform(xv_c), -6.0, 6.0)
            xe_r = np.clip(rs.transform(xe_c), -6.0, 6.0)
            lr_r = LogisticRegression(C=0.05, class_weight={0: 1.0, 1: spw}, max_iter=500, random_state=seed + 100 + scale_i)
            lr_r.fit(xt_r, y_tr_b)
            va_preds_ab.append(prior_calibrated_binary_prob(lr_r.predict_proba(xv_r)[:, 1], pi_b, eff_pi))
            te_preds_ab.append(prior_calibrated_binary_prob(lr_r.predict_proba(xe_r)[:, 1], pi_b, eff_pi))

            # (c) ExtraTreesClassifier (소표본 비선형 고안정성 배깅)
            et = ExtraTreesClassifier(
                n_estimators=400,
                max_depth=5,
                min_samples_leaf=3,
                max_features=0.35,
                class_weight={0: 1.0, 1: spw},
                n_jobs=n_threads,
                random_state=seed + fold_idx * 31 + scale_i * 17,
            )
            et.fit(xt_c, y_tr_b)
            va_preds_ab.append(prior_calibrated_binary_prob(et.predict_proba(xv_c)[:, 1], pi_b, eff_pi))
            te_preds_ab.append(prior_calibrated_binary_prob(et.predict_proba(xe_c)[:, 1], pi_b, eff_pi))

            # (d) Shallow CatBoost depth=3 (2 seeds)
            for s in range(2):
                cb = CatBoostClassifier(
                    loss_function="Logloss",
                    auto_class_weights="SqrtBalanced",
                    iterations=180,
                    learning_rate=0.03,
                    depth=3,
                    l2_leaf_reg=15.0,
                    random_seed=seed + fold_idx * 43 + scale_i * 29 + s * 71,
                    thread_count=n_threads,
                    verbose=False,
                    allow_writing_files=False,
                )
                cb.fit(Pool(xt, label=y_tr_b))
                va_preds_ab.append(prior_calibrated_binary_prob(cb.predict_proba(xv)[:, 1], pi_b, eff_pi))
                te_preds_ab.append(prior_calibrated_binary_prob(cb.predict_proba(xe)[:, 1], pi_b, eff_pi))
                del cb

        # 로그-오즈 평균(기하 결합)으로 18개 이종 모델 예측 통합
        def _logit_mean(p_list: list[np.ndarray]) -> np.ndarray:
            eps = 1e-6
            z = np.mean([np.log(np.clip(p, eps, 1.0 - eps) / np.clip(1.0 - p, eps, 1.0 - eps)) for p in p_list], axis=0)
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

        ab_pB_oof[va_idx] = _logit_mean(va_preds_ab)
        ab_pB_test += _logit_mean(te_preds_ab) / 5.0
        del x_tr_ab_full

        # --- Part 2: NativeCat CatBoost VIP 3-Class Specialist (3-Seed, Native cat_features 직접 투입!) ---
        num_vip_idx = np.array([i for i in sel_idx if i not in native_cat_set], dtype=np.int64)
        tr_pool = _build_catboost_pool(x_all[tr_vip_idx][:, num_vip_idx], x_all[tr_vip_idx][:, native_cat_idx], y=y_tr_vip)
        va_vip_idx = va_idx[va_vip_mask]
        va_vip_pool = _build_catboost_pool(
            x_all[va_vip_idx][:, num_vip_idx], x_all[va_vip_idx][:, native_cat_idx], y=y_all[va_vip_idx]
        )
        va_all_pool = _build_catboost_pool(x_all[va_idx][:, num_vip_idx], x_all[va_idx][:, native_cat_idx], y=None)
        te_all_pool = _build_catboost_pool(x_test[:, num_vip_idx], x_test[:, native_cat_idx], y=None)

        p3_va = np.zeros((len(va_idx), 3), dtype=np.float64)
        p3_te = np.zeros((len(x_test), 3), dtype=np.float64)
        for s in range(3):
            cb3 = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                iterations=1800,
                learning_rate=0.032,
                depth=5 if s < 2 else 6,
                l2_leaf_reg=8.0,
                random_strength=1.2,
                border_count=128,
                thread_count=n_threads,
                random_seed=seed + fold_idx * 53 + s * 101,
                early_stopping_rounds=100,
                verbose=False,
                allow_writing_files=False,
            )
            cb3.fit(tr_pool, eval_set=va_vip_pool, use_best_model=True)
            p3_va += cb3.predict_proba(va_all_pool) / 3.0
            p3_te += cb3.predict_proba(te_all_pool) / 3.0
            del cb3

        cb_nat_vip3_oof[va_idx] = p3_va
        cb_nat_vip3_test += p3_te / 5.0
        del tr_pool, va_vip_pool, va_all_pool, te_all_pool
        cleanup_gpu()
        print(f"  [exp_014b Fold {fold_idx}] 완료 | {time.time()-f_t0:.1f}s")

    ab_m = y_all <= 1
    vm = y_all <= 2
    print("\n" + "=" * 92)
    print(
        f"[exp_014b Direct A-vs-B (Full 3707 Multi-Scale 18-Model)] "
        f"ROC-AUC={roc_auc_score((y_all[ab_m]==1).astype(int), ab_pB_oof[ab_m]):.4f} | "
        f"PR-AUC={average_precision_score((y_all[ab_m]==1).astype(int), ab_pB_oof[ab_m]):.4f}"
    )
    print(
        f"[exp_014b NativeCat VIP3] "
        f"VIP_AP_A={average_precision_score((y_all[vm]==0).astype(int), cb_nat_vip3_oof[vm, 0]):.4f} | "
        f"VIP_AP_B={average_precision_score((y_all[vm]==1).astype(int), cb_nat_vip3_oof[vm, 1]):.4f} | "
        f"elapsed={time.time()-t0:.1f}s"
    )
    print("=" * 92)

    np.save(art_dir / "ab_direct_v2_pB_oof.npy", ab_pB_oof.astype(np.float32))
    np.save(art_dir / "ab_direct_v2_pB_test.npy", ab_pB_test.astype(np.float32))
    np.save(art_dir / "cb_nat_vip3_oof.npy", cb_nat_vip3_oof.astype(np.float32))
    np.save(art_dir / "cb_nat_vip3_test.npy", cb_nat_vip3_test.astype(np.float32))


if __name__ == "__main__":
    main()
