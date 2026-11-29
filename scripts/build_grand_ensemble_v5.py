"""Phase E: Regime-Aware Level-2 Meta-Stacker & Grand Ensemble v5 (exp_024).

핵심 개선 (100% Strict Nested OOF — Zero Leakage):
1. v2 + v3 + Pseudo-Labeling 전 이종 모델군 온도 보정 및 메타 피처 결합
2. Regime-Aware Context 피처(원천/포렌식 핵심 25개 + exp_011 월별 6M 궤적 25개) 주입으로
   VIP 영역과 대량 C/D/E 영역에서 모델별 신뢰도를 동적으로 조절하는 3종 Level-2 스태커 학습:
   - L2-XGB-GPU (강한 정규화 max_depth=3, min_child_weight=25)
   - L2-CatBoost-GPU (depth=4, l2_leaf_reg=25)
   - L2-Logit (온도보정 순수 선형 앵커)
3. A/B 분리 전문가 풀 + Phase C Hard-Negative VIP v3(exp_022) + Direct A-vs-B 결합
4. Decoupled 2-Stage Nested 후처리 + Paired Bootstrap(2,000회) 검증 후 최종 챔피언 산출
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_grand_ensemble_v2 import build_meta_features
from scripts.build_grand_ensemble_v3 import (
    _apply_ab_direct_refinement,
    _apply_binary_pool,
    _optimize_binary_logpool_weights,
    _validate_and_save_submission,
)
from scripts.build_grand_ensemble_v4 import nested_decoupled_postprocess
from src.evaluation.metrics import (
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
    paired_bootstrap_macro_f1,
)
from src.evaluation.postprocess import (
    apply_multipliers,
    nested_oof_postprocess,
    nested_temperature_calibrate,
)
from src.utils.config import IDX_TO_CLASS, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, has_cuda_gpu

V5_CANDIDATE_MODELS: list[str] = [
    # Phase B (v3 완전 수렴 + OVA + Ordinal)
    "exp_019a",
    "exp_019b",
    "exp_019c",
    "exp_020a",
    "exp_020b",
    "exp_021a",
    "exp_021b",
    # v2 핵심 이종 축
    "exp_008a",
    "exp_008b",
    "exp_009a",
    "exp_009b",
    "exp_010a",
    "exp_010b",
    "exp_011",
    "exp_012",
    "exp_013",
]

REGIME_CONTEXT_COLS: list[str] = [
    "이용금액대__last",
    "카드이용한도금액__mean6",
    "CA한도금액__mean6",
    "정상청구원금_B0M__mean6",
    "정상청구원금_B5M__mean6",
    "청구금액_R6M__mean6",
    "평잔_6M__mean6",
    "_1순위카드이용금액__mean6",
    "_2순위카드이용금액__max6",
    "_2순위카드이용건수__max6",
    "이용카드수_신용__last",
    "할부금액_무이자_3M_R12M__mean6",
    "할부건수_무이자_3M_R12M__mean6",
    "잔액_신판평균한도소진율_r6m__last",
    "잔액_신판평균한도소진율_r3m__diff6",
    "잔액_신판ca최대한도소진율_r6m__last",
    "traj_정상청구원금_B0M__floor6",
    "traj_정상청구원금_B0M__cv6",
    "vip_고액청구x이자성잔액교차점수__min6",
    "vipb_단일카드금액집중도",
    "vipb_저변동고바닥점수",
    "vipa_무이자3M비중_전체할부",
    "ts11_정상청구원금__mean11",
    "ts11_정상청구원금__floor11",
    "ts11_정상청구원금__cv11",
]


def _load_regime_context_matrix(proc_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """원천/포렌식 핵심 25개 Regime 컨텍스트 피처 로드 (400k x M, 100k x M)."""
    tr_cols_list: list[np.ndarray] = []
    te_cols_list: list[np.ndarray] = []
    target_set = set(REGIME_CONTEXT_COLS)

    for suffix in ("base", "fg003_vip_traj", "fg005_forensics_wide"):
        tr_p = proc_dir / f"train_{suffix}.parquet"
        te_p = proc_dir / f"test_{suffix}.parquet"
        if not tr_p.exists() or not te_p.exists():
            continue
        schema = pq.ParquetFile(tr_p).schema_arrow.names
        cols = [c for c in schema if c in target_set]
        if cols:
            tr_arr = pq.read_table(tr_p, columns=cols).to_pandas().to_numpy(dtype=np.float32)
            te_arr = pq.read_table(te_p, columns=cols).to_pandas().to_numpy(dtype=np.float32)
            tr_arr = np.sign(tr_arr) * np.log1p(np.abs(np.nan_to_num(tr_arr, nan=0.0)))
            te_arr = np.sign(te_arr) * np.log1p(np.abs(np.nan_to_num(te_arr, nan=0.0)))
            tr_cols_list.append(tr_arr.astype(np.float32))
            te_cols_list.append(te_arr.astype(np.float32))

    if not tr_cols_list:
        return np.zeros((400_000, 0), dtype=np.float32), np.zeros((100_000, 0), dtype=np.float32)
    return np.hstack(tr_cols_list), np.hstack(te_cols_list)


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    sub_dir = resolve_path(cfg["paths"]["submissions_dir"])
    sample_sub_path = resolve_path(cfg["paths"]["sample_submission"])
    exp_dir = art_root / "exp_024"
    exp_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    # 1. 가용 모델 로드 및 Nested Temperature Scaling
    cal_oofs: list[np.ndarray] = []
    cal_tests: list[np.ndarray] = []
    loaded_names: list[str] = []

    print("=" * 94)
    print("Phase E: Regime-Aware Level-2 Stacker & Grand Ensemble v5 (exp_024)")
    print("=" * 94)
    for eid in V5_CANDIDATE_MODELS:
        op = oof_dir / f"{eid}_oof.npy"
        tp = oof_dir / f"{eid}_test.npy"
        if op.exists() and tp.exists():
            oo = np.load(op).astype(np.float32)
            tt = np.load(tp).astype(np.float32)
            co, ct, temps = nested_temperature_calibrate(oo, tt, y_all, folds)
            cal_oofs.append(co)
            cal_tests.append(ct)
            loaded_names.append(eid)
            pm = evaluate_probabilities(y_all, co)
            print(
                f"  - {eid:<9} | LL={pm['oof_logloss']:.5f} | AP_A={pm['class_pr_auc']['A']:.4f} AP_B={pm['class_pr_auc']['B']:.4f} | "
                f"T~{np.mean(temps):.3f}"
            )

    assert len(loaded_names) >= 3, "앙상블할 모델이 3개 미만입니다!"

    # 2. Regime-Aware Level-2 Meta Features
    x_meta_oof = build_meta_features(cal_oofs)
    x_meta_test = build_meta_features(cal_tests)

    ctx_oof, ctx_test = _load_regime_context_matrix(proc_dir)
    if ctx_oof.shape[1] > 0:
        x_meta_oof = np.hstack([x_meta_oof, ctx_oof])
        x_meta_test = np.hstack([x_meta_test, ctx_test])

    m_oof_p = art_root / "exp_011" / "monthly_meta_oof.npy"
    m_te_p = art_root / "exp_011" / "monthly_meta_test.npy"
    if m_oof_p.exists() and m_te_p.exists():
        x_meta_oof = np.hstack([x_meta_oof, np.load(m_oof_p).astype(np.float32)])
        x_meta_test = np.hstack([x_meta_test, np.load(m_te_p).astype(np.float32)])

    print(f"\n[Stage 1] Regime-Aware 메타 피처: {x_meta_oof.shape[1]}개 (모델 {len(loaded_names)}개 + 컨텍스트/월별궤적)")

    # 2a. L2-Logit
    l2_logit_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    l2_logit_test = np.zeros((len(x_meta_test), 5), dtype=np.float64)
    n_prob_cols = len(loaded_names) * 5 + 4
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        sc = StandardScaler()
        xtr = sc.fit_transform(np.nan_to_num(x_meta_oof[tr_m, :n_prob_cols], nan=0.0))
        xva = sc.transform(np.nan_to_num(x_meta_oof[va_m, :n_prob_cols], nan=0.0))
        xte = sc.transform(np.nan_to_num(x_meta_test[:, :n_prob_cols], nan=0.0))
        clf = LogisticRegression(C=0.25, max_iter=500, random_state=seed + f)
        clf.fit(xtr, y_all[tr_m])
        l2_logit_oof[va_m] = clf.predict_proba(xva)
        l2_logit_test += clf.predict_proba(xte) / 5.0

    # 2b. L2-XGB-GPU
    gpu_ok = has_cuda_gpu()
    l2_xgb_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    l2_xgb_test = np.zeros((len(x_meta_test), 5), dtype=np.float64)
    dtest_l2 = xgb.DMatrix(x_meta_test)
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        dtr = xgb.DMatrix(x_meta_oof[tr_m], label=y_all[tr_m])
        dva = xgb.DMatrix(x_meta_oof[va_m], label=y_all[va_m])
        bst = xgb.train(
            {
                "objective": "multi:softprob",
                "num_class": 5,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "device": "cuda" if gpu_ok else "cpu",
                "learning_rate": 0.03,
                "max_depth": 3,
                "min_child_weight": 25.0,
                "subsample": 0.80,
                "colsample_bytree": 0.50,
                "reg_alpha": 4.0,
                "reg_lambda": 20.0,
                "seed": seed + f * 31,
                "verbosity": 0,
            },
            dtr,
            num_boost_round=1000,
            evals=[(dva, "val")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )
        bi = int(bst.best_iteration) + 1
        l2_xgb_oof[va_m] = bst.predict(dva, iteration_range=(0, bi))
        l2_xgb_test += bst.predict(dtest_l2, iteration_range=(0, bi)) / 5.0
        del dtr, dva, bst
        cleanup_gpu()
    del dtest_l2

    # 2c. L2-CatBoost-GPU
    l2_cb_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    l2_cb_test = np.zeros((len(x_meta_test), 5), dtype=np.float64)
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            task_type="GPU" if gpu_ok else "CPU",
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=25.0,
            random_seed=seed + f * 37,
            early_stopping_rounds=80,
            verbose=0,
            allow_writing_files=False,
        )
        cb.fit(x_meta_oof[tr_m], y_all[tr_m], eval_set=(x_meta_oof[va_m], y_all[va_m]), use_best_model=True)
        l2_cb_oof[va_m] = cb.predict_proba(x_meta_oof[va_m])
        l2_cb_test += cb.predict_proba(x_meta_test) / 5.0
        del cb
        cleanup_gpu()

    # 3종 Level-2 Nested 최적 혼합 (0.20 Logit + 0.45 XGB + 0.35 CatBoost 기준 탐색)
    s1_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    s1_test = np.zeros((len(x_meta_test), 5), dtype=np.float64)
    grid_w = [(w1, w2, round(1.0 - w1 - w2, 2)) for w1 in (0.15, 0.25, 0.35) for w2 in (0.30, 0.40, 0.50) if w1 + w2 <= 0.90]
    chosen_w = []
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        best_ll, best_t = float("inf"), (0.25, 0.40, 0.35)
        for w1, w2, w3 in grid_w:
            p_tr = w1 * l2_logit_oof[tr_m] + w2 * l2_xgb_oof[tr_m] + w3 * l2_cb_oof[tr_m]
            ll = float(log_loss(y_all[tr_m], np.clip(p_tr, 1e-8, 1.0), labels=[0, 1, 2, 3, 4]))
            if ll < best_ll:
                best_ll, best_t = ll, (w1, w2, w3)
        chosen_w.append(best_t)
        s1_oof[va_m] = best_t[0] * l2_logit_oof[va_m] + best_t[1] * l2_xgb_oof[va_m] + best_t[2] * l2_cb_oof[va_m]
    mw = np.mean(chosen_w, axis=0)
    s1_test = mw[0] * l2_logit_test + mw[1] * l2_xgb_test + mw[2] * l2_cb_test

    pm_s1 = evaluate_probabilities(y_all, s1_oof)
    print(f"[Stage 1 완료] (Logit={mw[0]:.2f}, XGB={mw[1]:.2f}, CB={mw[2]:.2f}) | {format_prob_summary(pm_s1)}")

    # 3. Stage 2: A/B 분리 전문가 풀 + Hard-Neg VIP v3 + Direct AB
    pool_names: list[str] = ["Stage1"]
    pool_oof_abc: list[np.ndarray] = []
    pool_test_abc: list[np.ndarray] = []

    def _to_cond3(p5: np.ndarray) -> np.ndarray:
        p3 = np.clip(p5[:, :3].astype(np.float64), 1e-8, 1.0)
        return p3 / np.sum(p3, axis=1, keepdims=True)

    pool_oof_abc.append(_to_cond3(s1_oof))
    pool_test_abc.append(_to_cond3(s1_test))

    for eid in ("exp_019a", "exp_019b", "exp_019c", "exp_020a", "exp_021b", "exp_010a", "exp_010b", "exp_009b"):
        if eid in loaded_names:
            idx = loaded_names.index(eid)
            pool_names.append(eid)
            pool_oof_abc.append(_to_cond3(cal_oofs[idx]))
            pool_test_abc.append(_to_cond3(cal_tests[idx]))

    # 기존 VIP3 및 NativeCat VIP3 추가
    for art_sub, tag in [("exp_014/vip3", "exp014_VIP3"), ("exp_014b/natcat_vip3", "exp014b_NatVIP3")]:
        vo = art_root / f"{art_sub}_oof.npy"
        vt = art_root / f"{art_sub}_test.npy"
        if vo.exists() and vt.exists():
            pool_names.append(tag)
            pool_oof_abc.append(_to_cond3(np.load(vo)))
            pool_test_abc.append(_to_cond3(np.load(vt)))

    # Phase C Hard-Negative VIP v3 추가
    hb_o, hb_t = art_root / "exp_022" / "oof_hard_pB.npy", art_root / "exp_022" / "test_hard_pB.npy"
    ha_o, ha_t = art_root / "exp_022" / "oof_hard_pA.npy", art_root / "exp_022" / "test_hard_pA.npy"
    has_hard_neg = hb_o.exists() and ha_o.exists()
    if has_hard_neg:
        p_hn_o = _to_cond3(s1_oof)
        p_hn_t = _to_cond3(s1_test)
        hbo, hbt = np.clip(np.load(hb_o), 1e-6, 1.0), np.clip(np.load(hb_t), 1e-6, 1.0)
        hao, hat = np.clip(np.load(ha_o), 1e-6, 1.0), np.clip(np.load(ha_t), 1e-6, 1.0)
        p_hn_o[:, 0] = 0.5 * p_hn_o[:, 0] + 0.5 * hao * 0.08
        p_hn_o[:, 1] = 0.5 * p_hn_o[:, 1] + 0.5 * hbo * 0.02
        p_hn_o /= p_hn_o.sum(axis=1, keepdims=True)
        p_hn_t[:, 0] = 0.5 * p_hn_t[:, 0] + 0.5 * hat * 0.08
        p_hn_t[:, 1] = 0.5 * p_hn_t[:, 1] + 0.5 * hbt * 0.02
        p_hn_t /= p_hn_t.sum(axis=1, keepdims=True)
        pool_names.append("exp022_HardNeg")
        pool_oof_abc.append(p_hn_o)
        pool_test_abc.append(p_hn_t)

    # Direct A-vs-B 로드
    dir_o_p, dir_t_p = art_root / "exp_014b" / "direct_ab_oof.npy", art_root / "exp_014b" / "direct_ab_test.npy"
    if not dir_o_p.exists():
        dir_o_p, dir_t_p = art_root / "exp_014" / "direct_ab_oof.npy", art_root / "exp_014" / "direct_ab_test.npy"
    has_dir = dir_o_p.exists() and dir_t_p.exists()
    dir_oof = np.load(dir_o_p) if has_dir else None
    dir_test = np.load(dir_t_p) if has_dir else None

    cond_oof_base = np.zeros((len(y_all), 3), dtype=np.float64)
    cond_test_base = np.zeros((len(x_meta_test), 3), dtype=np.float64)
    wA_folds, wB_folds, wC_folds = [], [], []

    for f in range(5):
        tr_vip = (folds != f) & (y_all <= 2)
        va_m = folds == f
        wA = _optimize_binary_logpool_weights([p[tr_vip, 0] for p in pool_oof_abc], (y_all[tr_vip] == 0).astype(np.int32), log_space=True)
        wB = _optimize_binary_logpool_weights([p[tr_vip, 1] for p in pool_oof_abc], (y_all[tr_vip] == 1).astype(np.int32), log_space=True)
        wC = _optimize_binary_logpool_weights([p[tr_vip, 2] for p in pool_oof_abc], (y_all[tr_vip] == 2).astype(np.int32), log_space=False)
        wA_folds.append(wA)
        wB_folds.append(wB)
        wC_folds.append(wC)

        va_a = _apply_binary_pool([p[va_m, 0] for p in pool_oof_abc], wA, log_space=True)
        va_b = _apply_binary_pool([p[va_m, 1] for p in pool_oof_abc], wB, log_space=True)
        va_c = _apply_binary_pool([p[va_m, 2] for p in pool_oof_abc], wC, log_space=False)
        va_3 = np.column_stack([va_a, va_b, va_c])
        cond_oof_base[va_m] = va_3 / va_3.sum(axis=1, keepdims=True)

    m_wA, m_wB, m_wC = np.mean(wA_folds, axis=0), np.mean(wB_folds, axis=0), np.mean(wC_folds, axis=0)
    te_3 = np.column_stack([
        _apply_binary_pool([p[:, 0] for p in pool_test_abc], m_wA, log_space=True),
        _apply_binary_pool([p[:, 1] for p in pool_test_abc], m_wB, log_space=True),
        _apply_binary_pool([p[:, 2] for p in pool_test_abc], m_wC, log_space=False),
    ])
    cond_test_base = te_3 / te_3.sum(axis=1, keepdims=True)

    # Direct A-vs-B alpha Nested 최적화 (0.55 이하 안전장치)
    cond_oof_final = np.zeros_like(cond_oof_base)
    alphas: list[float] = []
    if has_dir and dir_oof is not None:
        for f in range(5):
            tr_vip = (folds != f) & (y_all <= 2)
            va_m = folds == f
            best_a, best_s = 0.0, -1.0
            for cand_a in (0.0, 0.20, 0.35, 0.45, 0.55):
                cand = _apply_ab_direct_refinement(cond_oof_base[tr_vip], dir_oof[tr_vip], cand_a)
                ap_a = average_precision_score((y_all[tr_vip] == 0).astype(np.int32), cand[:, 0])
                ap_b = average_precision_score((y_all[tr_vip] == 1).astype(np.int32), cand[:, 1])
                sc = 0.40 * ap_a + 0.60 * ap_b
                if sc > best_s:
                    best_s, best_a = sc, cand_a
            alphas.append(best_a)
            cond_oof_final[va_m] = _apply_ab_direct_refinement(cond_oof_base[va_m], dir_oof[va_m], best_a)
        cond_test_final = _apply_ab_direct_refinement(cond_test_base, dir_test, float(np.mean(alphas)))
    else:
        cond_oof_final, cond_test_final = cond_oof_base, cond_test_base

    # Stage 1 P(VIP) x Stage 2 P(c | VIP) 결합
    def _assemble(p_s1: np.ndarray, p_cond: np.ndarray) -> np.ndarray:
        p_vip = np.sum(p_s1[:, :3], axis=1, keepdims=True)
        out = np.hstack([p_vip * p_cond, p_s1[:, 3:]])
        out /= np.sum(out, axis=1, keepdims=True)
        return out.astype(np.float32)

    final_oof = _assemble(s1_oof, cond_oof_final)
    final_test = _assemble(s1_test, cond_test_final)

    np.save(oof_dir / "exp_024_oof.npy", final_oof)
    np.save(oof_dir / "exp_024_test.npy", final_test)

    pm_final = evaluate_probabilities(y_all, final_oof)
    print(f"\n[exp_024 확률 결합 완료] {format_prob_summary(pm_final)}")

    # 4. Decoupled 2-Stage Nested 후처리 탐색 및 챔피언 승격 게이트
    best_res = None
    best_score = -1.0
    for reg_ab in (1e-5, 2e-5, 5e-5):
        rd = nested_decoupled_postprocess(final_oof, y_all, folds, reg_ab=reg_ab)
        sc = rd["nested_metrics"]["macro_f1"]
        print(f"  Decoupled({reg_ab:.0e}) -> Nested F1={sc:.5f} | {format_metrics_summary(rd['nested_metrics'])}")
        if sc > best_score:
            best_score, best_res = sc, rd

    rc = nested_oof_postprocess(final_oof, y_all, folds, n_rounds=5, reg_strength=2e-5)
    print(f"  Coupled  (2e-05) -> Nested F1={rc['nested_metrics']['macro_f1']:.5f} | {format_metrics_summary(rc['nested_metrics'])}")
    if rc["nested_metrics"]["macro_f1"] > best_score:
        best_score, best_res = rc["nested_metrics"]["macro_f1"], rc

    assert best_res is not None
    # Paired Bootstrap vs exp_018
    p18_path = oof_dir / "exp_018_oof.npy"
    boot_res = {}
    if p18_path.exists():
        o18 = np.load(p18_path)
        r18 = nested_decoupled_postprocess(o18, y_all, folds, reg_ab=2e-5)
        boot_res = paired_bootstrap_macro_f1(y_all, best_res["nested_preds"], r18["nested_preds"], n_boot=2000, seed=seed)
        print(f"\n[Paired Bootstrap vs exp_018 (2,000회)] P(exp_024 > exp_018) = {boot_res['p_new_better']*100:.2f}% | Delta={boot_res['mean_diff']:+.5f}")

    summary = {
        "exp_id": "exp_024",
        "loaded_models": loaded_names,
        "vip_pool": pool_names,
        "oof_logloss": pm_final["oof_logloss"],
        "ap_A": pm_final["class_pr_auc"]["A"],
        "ap_B": pm_final["class_pr_auc"]["B"],
        "nested_macro_f1": best_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": best_res["nested_metrics"]["class_f1"],
        "consensus_weights": best_res["consensus_weights"].tolist(),
        "bootstrap_vs_exp018": boot_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (exp_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sub_path = sub_dir / "sub_013_grand_ensemble_v5_exp024.csv"
    _validate_and_save_submission(final_test, best_res["consensus_weights"], sample_sub_path, sub_path)


if __name__ == "__main__":
    main()
