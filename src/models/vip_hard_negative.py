"""Phase C: Hard-Negative Mining VIP Specialist v3 (exp_022).

exp_018 OOF 포렌식 결과:
- True B(24명)의 FN 16건과 FP 21건이 거의 전부 상위 C 경계에서 발생.
- 기존 VIP 모델은 B(19명)를 쉬운 C 17,000명 전체와 비교해 정밀 경계 학습이 희석됨.

핵심 설계 (Strict Zero Leakage):
1. 각 Fold f의 Train 내부(folds != f)에서만 Stage 1 OOF(pB, pA) 상위 Hard-Negative 추출:
   - B Hard-Neg Specialist: True B(~19) vs Train 내 pB 상위 1,500명 Hard-Negative
   - A Hard-Neg Specialist: True A(~130) vs Train 내 pA 상위 3,000명 Hard-Negative
2. 10-Fold Stratified Inner Bagging(내부 Train B 17~18명 보존) x 4종 초저분산 이종 분류기:
   - L2 Regularized Logistic (Signed-Log1p + RankGauss)
   - ExtraTrees Shallow (max_depth=5, min_samples_leaf=3)
   - LightGBM Shallow (num_leaves=7, max_depth=3, min_child_samples=5)
   - CatBoost Shallow (depth=4, l2_leaf_reg=15)
3. 산출물: oof_hard_pB, test_hard_pB, oof_hard_pA, test_hard_pA -> Grand Ensemble v5(exp_024)에 공급.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from src.evaluation.metrics import (
    evaluate_predictions,
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
)
from src.evaluation.postprocess import nested_oof_postprocess
from src.features.forensics_and_wide import compute_fold_peer_and_manifold_features
from src.models.lgbm_trainer import load_feature_matrix
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed


def _select_task_auc_features(
    x_pool: np.ndarray,
    y_bin: np.ndarray,
    feat_names: list[str],
    top_k: int = 140,
) -> np.ndarray:
    """Hard-Negative Pool 내부에서 이진 타겟(B 또는 A)과의 ROC-AUC |AUC - 0.5| 상위 피처 선별 (Zero Leakage)."""
    n_feats = x_pool.shape[1]
    scores = np.zeros(n_feats, dtype=np.float64)
    # 포렌식 핵심 접두사는 보너스 가중
    for j in range(n_feats):
        col = x_pool[:, j]
        finite = np.isfinite(col)
        if np.sum(finite) < 20:
            continue
        c_sub = col[finite]
        y_sub = y_bin[finite]
        if np.std(c_sub) < 1e-9 or len(np.unique(y_sub)) < 2:
            continue
        try:
            auc = roc_auc_score(y_sub, c_sub)
            diff = abs(auc - 0.5)
            if feat_names[j].startswith(("vipb_", "vipa_", "ts11_", "mfd_", "peer_z_")):
                diff *= 1.15
            scores[j] = diff
        except Exception:
            continue
    return np.sort(np.argsort(scores)[::-1][: min(top_k, n_feats)])


def _fit_predict_hard_negative_task(
    task_name: str,
    x_pool_tr: np.ndarray,
    y_pool_bin: np.ndarray,
    x_va_all: np.ndarray,
    x_te_all: np.ndarray,
    feat_names: list[str],
    top_k_auc: int = 140,
    n_inner_splits: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """단일 Fold의 Hard-Negative Pool에 대해 10-Fold Inner Bagging x 4종 모델 학습 및 Val/Test 예측."""
    sel_idx = _select_task_auc_features(x_pool_tr, y_pool_bin, feat_names, top_k=top_k_auc)
    xp = np.nan_to_num(x_pool_tr[:, sel_idx], nan=0.0).astype(np.float32)
    xva = np.nan_to_num(x_va_all[:, sel_idx], nan=0.0).astype(np.float32)
    xte = np.nan_to_num(x_te_all[:, sel_idx], nan=0.0).astype(np.float32)

    n_pos = int(np.sum(y_pool_bin == 1))
    actual_splits = max(3, min(n_inner_splits, n_pos))
    skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)

    inner_oof = np.zeros(len(xp), dtype=np.float64)
    va_pred = np.zeros(len(xva), dtype=np.float64)
    te_pred = np.zeros(len(xte), dtype=np.float64)

    # 모델별 4종 가중 (L2-Logit 0.30, ExtraTrees 0.25, LGBM 0.20, CatBoost 0.25)
    for in_f, (in_tr, in_va) in enumerate(skf.split(xp, y_pool_bin)):
        xi_tr, yi_tr = xp[in_tr], y_pool_bin[in_tr]
        xi_va, yi_va = xp[in_va], y_pool_bin[in_va]

        # 1) L2 Regularized Logistic (Signed-Log1p + QuantileNormal)
        qt = QuantileTransformer(n_quantiles=min(400, len(xi_tr)), output_distribution="normal", random_state=seed + in_f)
        sc = StandardScaler()
        xi_tr_log = np.sign(xi_tr) * np.log1p(np.abs(xi_tr))
        xi_va_log = np.sign(xi_va) * np.log1p(np.abs(xi_va))
        xva_log = np.sign(xva) * np.log1p(np.abs(xva))
        xte_log = np.sign(xte) * np.log1p(np.abs(xte))

        z_tr = sc.fit_transform(qt.fit_transform(xi_tr_log))
        z_in_va = sc.transform(qt.transform(xi_va_log))
        z_va = sc.transform(qt.transform(xva_log))
        z_te = sc.transform(qt.transform(xte_log))

        lr_clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=seed + in_f)
        lr_clf.fit(z_tr, yi_tr)
        p_in_lr = lr_clf.predict_proba(z_in_va)[:, 1]
        p_va_lr = lr_clf.predict_proba(z_va)[:, 1]
        p_te_lr = lr_clf.predict_proba(z_te)[:, 1]

        # 2) ExtraTrees Shallow
        et_clf = ExtraTreesClassifier(
            n_estimators=350,
            max_depth=5,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=8,
            random_state=seed + in_f * 7,
        )
        et_clf.fit(xi_tr, yi_tr)
        p_in_et = et_clf.predict_proba(xi_va)[:, 1]
        p_va_et = et_clf.predict_proba(xva)[:, 1]
        p_te_et = et_clf.predict_proba(xte)[:, 1]

        # 3) LightGBM Shallow
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_alpha=2.0,
            reg_lambda=10.0,
            is_unbalance=True,
            n_jobs=8,
            random_state=seed + in_f * 13,
            verbose=-1,
        )
        lgb_clf.fit(xi_tr, yi_tr)
        p_in_lgb = lgb_clf.predict_proba(xi_va)[:, 1]
        p_va_lgb = lgb_clf.predict_proba(xva)[:, 1]
        p_te_lgb = lgb_clf.predict_proba(xte)[:, 1]

        # 4) CatBoost Shallow
        pos_w = float(max(1.0, (len(yi_tr) - np.sum(yi_tr)) / max(1, np.sum(yi_tr))))
        cb_clf = CatBoostClassifier(
            iterations=450,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=15.0,
            scale_pos_weight=min(pos_w, 30.0),
            random_seed=seed + in_f * 19,
            verbose=0,
            allow_writing_files=False,
            thread_count=8,
        )
        cb_clf.fit(xi_tr, yi_tr)
        p_in_cb = cb_clf.predict_proba(xi_va)[:, 1]
        p_va_cb = cb_clf.predict_proba(xva)[:, 1]
        p_te_cb = cb_clf.predict_proba(xte)[:, 1]

        inner_oof[in_va] = 0.30 * p_in_lr + 0.25 * p_in_et + 0.20 * p_in_lgb + 0.25 * p_in_cb
        va_pred += (0.30 * p_va_lr + 0.25 * p_va_et + 0.20 * p_va_lgb + 0.25 * p_va_cb) / actual_splits
        te_pred += (0.30 * p_te_lr + 0.25 * p_te_et + 0.20 * p_te_lgb + 0.25 * p_te_cb) / actual_splits

    pool_auc = float(roc_auc_score(y_pool_bin, inner_oof))
    return va_pred.astype(np.float32), te_pred.astype(np.float32), pool_auc


def train_hard_negative_vip_v3_cv(
    exp_id: str = "exp_022",
    hard_neg_b: int = 1500,
    hard_neg_a: int = 3000,
    top_k_global: int = 600,
) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    artifacts_dir = art_root / exp_id
    oof_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    # Stage 1 Teacher OOF 수집 (가용한 v3 + v2 최고 모델 평균)
    teacher_cands = ["exp_019a", "exp_019b", "exp_020a", "exp_021a", "exp_016", "exp_018"]
    loaded_oofs: list[np.ndarray] = []
    loaded_tests: list[np.ndarray] = []
    used_teachers: list[str] = []
    for eid in teacher_cands:
        op = oof_dir / f"{eid}_oof.npy"
        tp = oof_dir / f"{eid}_test.npy"
        if op.exists() and tp.exists():
            loaded_oofs.append(np.load(op).astype(np.float64))
            loaded_tests.append(np.load(tp).astype(np.float64))
            used_teachers.append(eid)
    assert len(loaded_oofs) > 0, "Stage 1 Teacher OOF가 최소 1개 이상 필요합니다!"
    base_oof = np.mean(loaded_oofs, axis=0).astype(np.float32)
    base_test = np.mean(loaded_tests, axis=0).astype(np.float32)
    print(f"[{exp_id}] Hard-Negative Teacher ({len(used_teachers)}개): {used_teachers}")

    tr_paths = [
        p
        for p in (
            proc_dir / "train_base.parquet",
            proc_dir / "train_fg001_time.parquet",
            proc_dir / "train_fg002_ratio.parquet",
            proc_dir / "train_fg003_vip_traj.parquet",
            proc_dir / "train_fg005_forensics_wide.parquet",
        )
        if p.exists()
    ]
    te_paths = [
        p
        for p in (
            proc_dir / "test_base.parquet",
            proc_dir / "test_fg001_time.parquet",
            proc_dir / "test_fg002_ratio.parquet",
            proc_dir / "test_fg003_vip_traj.parquet",
            proc_dir / "test_fg005_forensics_wide.parquet",
        )
        if p.exists()
    ]
    x_all, feat_names = load_feature_matrix(tr_paths)
    x_test, feat_names_te = load_feature_matrix(te_paths)
    assert feat_names == feat_names_te

    # 포렌식/VIP 피처 + scout_v3 상위 피처 인덱스 구성
    vip_prefix_idx = [
        i for i, n in enumerate(feat_names) if n.startswith(("vip", "ts11_", "traj_", "rat_", "_2순위카드", "할부금액_무이자"))
    ]

    oof_hard_b = np.zeros(len(y_all), dtype=np.float32)
    test_hard_b = np.zeros(len(x_test), dtype=np.float32)
    oof_hard_a = np.zeros(len(y_all), dtype=np.float32)
    test_hard_a = np.zeros(len(x_test), dtype=np.float32)

    ref_scout = "scout_v3" if (art_root / "scout_v3" / "fold0_gains.npy").exists() else "exp_008a"
    aucs_b: list[float] = []
    aucs_a: list[float] = []

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]
        y_tr = y_all[tr_idx]

        # Fold별 무누수 피처 후보 집합 (VIP 포렌식 전체 + scout 상위)
        g_path = art_root / ref_scout / f"fold{fold_idx}_gains.npy"
        if g_path.exists():
            g = np.load(g_path)[: len(feat_names)]
            top_g_idx = list(np.argsort(g)[::-1][:top_k_global])
        else:
            top_g_idx = list(range(min(top_k_global, len(feat_names))))
        cand_idx = np.array(sorted(set(vip_prefix_idx) | set(top_g_idx)), dtype=np.int64)
        cand_names = [feat_names[i] for i in cand_idx]

        # Fold-internal Peer & Manifold 피처 추가
        pm_tr, pm_va, pm_te, pm_names = compute_fold_peer_and_manifold_features(
            x_all[tr_idx], y_tr, x_all[va_idx], x_test, feat_names
        )

        # Stage 1 OOF 확률을 메타 피처로 결합 (Train 내부 OOF만 참조하므로 Zero Leakage)
        s1_tr = np.log(np.clip(base_oof[tr_idx], 1e-6, 1.0)).astype(np.float32)
        s1_va = np.log(np.clip(base_oof[va_idx], 1e-6, 1.0)).astype(np.float32)
        s1_te = np.log(np.clip(base_test, 1e-6, 1.0)).astype(np.float32)
        s1_names = [f"s1_logp_{c}" for c in ("A", "B", "C", "D", "E")]

        full_names = cand_names + pm_names + s1_names

        # --- Task B: True B vs Top Hard-Negative B (in Train Fold only!) ---
        pos_b_mask = y_tr == 1
        neg_b_cand = np.where(~pos_b_mask)[0]
        neg_b_scores = base_oof[tr_idx[neg_b_cand], 1]
        hard_neg_b_local = neg_b_cand[np.argsort(neg_b_scores)[::-1][:hard_neg_b]]
        pool_b_local = np.concatenate([np.where(pos_b_mask)[0], hard_neg_b_local])
        y_pool_b = (y_tr[pool_b_local] == 1).astype(np.int32)

        x_pool_b = np.hstack([x_all[tr_idx[pool_b_local]][:, cand_idx], pm_tr[pool_b_local], s1_tr[pool_b_local]])
        x_va_mat = np.hstack([x_all[va_idx][:, cand_idx], pm_va, s1_va])
        x_te_mat = np.hstack([x_test[:, cand_idx], pm_te, s1_te])

        va_b, te_b, auc_b = _fit_predict_hard_negative_task(
            "B_HardNeg", x_pool_b, y_pool_b, x_va_mat, x_te_mat, full_names, top_k_auc=130, n_inner_splits=10, seed=seed + fold_idx * 31
        )
        oof_hard_b[va_idx] = va_b
        test_hard_b += te_b / 5.0
        aucs_b.append(auc_b)
        del x_pool_b

        # --- Task A: True A vs Top Hard-Negative A (in Train Fold only!) ---
        pos_a_mask = y_tr == 0
        neg_a_cand = np.where(~pos_a_mask)[0]
        neg_a_scores = base_oof[tr_idx[neg_a_cand], 0]
        hard_neg_a_local = neg_a_cand[np.argsort(neg_a_scores)[::-1][:hard_neg_a]]
        pool_a_local = np.concatenate([np.where(pos_a_mask)[0], hard_neg_a_local])
        y_pool_a = (y_tr[pool_a_local] == 0).astype(np.int32)

        x_pool_a = np.hstack([x_all[tr_idx[pool_a_local]][:, cand_idx], pm_tr[pool_a_local], s1_tr[pool_a_local]])
        va_a, te_a, auc_a = _fit_predict_hard_negative_task(
            "A_HardNeg", x_pool_a, y_pool_a, x_va_mat, x_te_mat, full_names, top_k_auc=160, n_inner_splits=10, seed=seed + fold_idx * 53
        )
        oof_hard_a[va_idx] = va_a
        test_hard_a += te_a / 5.0
        aucs_a.append(auc_a)

        del x_pool_a, x_va_mat, x_te_mat, pm_tr, pm_va, pm_te
        gc.collect()
        print(
            f"  [Fold {fold_idx}] Inner Pool ROC-AUC: B={auc_b:.4f}, A={auc_a:.4f} | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )

    del x_all, x_test
    gc.collect()

    np.save(artifacts_dir / "oof_hard_pB.npy", oof_hard_b)
    np.save(artifacts_dir / "test_hard_pB.npy", test_hard_b)
    np.save(artifacts_dir / "oof_hard_pA.npy", oof_hard_a)
    np.save(artifacts_dir / "test_hard_pA.npy", test_hard_a)

    # Stage 1 확률의 VIP Pool(pA+pB+pC >= 0.05) 내부에서 Hard-Neg 순위 결합으로 단독 검증용 OOF 생성
    def _combine_with_base(p_base: np.ndarray, h_a: np.ndarray, h_b: np.ndarray) -> np.ndarray:
        out = p_base.copy().astype(np.float64)
        vip_mass = out[:, 0] + out[:, 1] + out[:, 2]
        gate = np.clip(vip_mass / 0.15, 0.0, 1.0)
        # Hard-Neg 확률의 보수적 승수 결합 (C 오증폭 방지)
        out[:, 0] = out[:, 0] * (1.0 - 0.35 * gate) + 0.35 * gate * vip_mass * np.clip(h_a, 1e-6, 1.0) * 0.15
        out[:, 1] = out[:, 1] * (1.0 - 0.35 * gate) + 0.35 * gate * vip_mass * np.clip(h_b, 1e-6, 1.0) * 0.04
        out /= np.sum(out, axis=1, keepdims=True)
        return out.astype(np.float32)

    oof_probs = _combine_with_base(base_oof, oof_hard_a, oof_hard_b)
    test_probs = _combine_with_base(base_test, test_hard_a, test_hard_b)
    np.save(oof_dir / f"{exp_id}_oof.npy", oof_probs)
    np.save(oof_dir / f"{exp_id}_test.npy", test_probs)

    raw_metrics = evaluate_predictions(y_all, np.argmax(oof_probs, axis=1))
    prob_metrics = evaluate_probabilities(y_all, oof_probs)
    nested_res = nested_oof_postprocess(oof_probs, y_all, folds, n_rounds=3)

    summary = {
        "exp_id": exp_id,
        "model": "HardNeg_VIP_v3_10FoldBag",
        "teachers": used_teachers,
        "mean_pool_auc_B": round(float(np.mean(aucs_b)), 5),
        "mean_pool_auc_A": round(float(np.mean(aucs_a)), 5),
        "oof_logloss": prob_metrics["oof_logloss"],
        "ap_A": prob_metrics["class_pr_auc"]["A"],
        "ap_B": prob_metrics["class_pr_auc"]["B"],
        "raw_macro_f1": raw_metrics["macro_f1"],
        "nested_macro_f1": nested_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": nested_res["nested_metrics"]["class_f1"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (artifacts_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[{exp_id}] Prob   : {format_prob_summary(prob_metrics)}")
    print(f"[{exp_id}] Nested : {format_metrics_summary(nested_res['nested_metrics'])}")
    return summary


if __name__ == "__main__":
    train_hard_negative_vip_v3_cv()
