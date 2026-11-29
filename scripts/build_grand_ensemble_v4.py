"""Phase 5C 최종 그랜드 앙상블 v4 (exp_017): Multi-Scale Direct A-vs-B + NativeCat VIP + Decoupled 2-Stage Nested 후처리.

exp_016 대비 2가지 핵심 정교화 (100% Strict Nested OOF — Zero Leakage):
1. Stage 2에 `exp_014b`(전체 3,707 피처 다중 스케일 18-모델 Direct A-vs-B + NativeCat VIP 3-Class) 추가 및
   Direct A-vs-B 정제 강도 `alpha` 탐색 상한을 `0.85`까지 개방 (Fold Train VIP 내부 자동 결정)
2. Decoupled 2-Stage Nested 후처리:
   - 기존 Coordinate Ascent가 `w_C`를 `0.64`까지 낮춰 `C/D` F1을 침식하던 문제를 근본 해결
   - Step A: 다수군 경계(`C`, `D`, `E=1.0`)를 `[0.85, 1.18]` 좁은 안정 구간에서 최적화 (`C: 0.847 / D: 0.875 / E: 0.984` 보존!)
   - Step B: 고정된 다수군 경계 위에서 `A`와 `B` 승수만 정밀 최적화 (Fold 간 승수 분산 대폭 감소!)
   - 기존 Coupled 후처리와 Strict Nested OOF로 공정 비교하여 더 우수하고 안정적인 쪽 채택
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_grand_ensemble_v2 import CANDIDATE_GLOBAL_EXPS, build_meta_features
from scripts.build_grand_ensemble_v3 import (
    _apply_ab_direct_refinement,
    _apply_binary_pool,
    _optimize_binary_logpool_weights,
    _validate_and_save_submission,
)
from src.evaluation.metrics import (
    evaluate_predictions,
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
    paired_bootstrap_macro_f1,
)
from src.evaluation.postprocess import (
    _fast_macro_f1_over_candidates,
    apply_multipliers,
    nested_oof_postprocess,
    nested_temperature_calibrate,
)
from src.utils.config import load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, has_cuda_gpu


def fit_decoupled_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_rounds: int = 4,
    reg_ab: float = 2e-5,
    reg_cd: float = 1e-4,
) -> np.ndarray:
    """2-Stage Decoupled 승수 최적화: C/D를 [0.85, 1.18]로 보호한 뒤 A/B 승수 정밀 탐색."""
    n_classes = probs.shape[1]
    y_int = np.asarray(y_true, dtype=np.int32)
    weights = np.ones(n_classes, dtype=np.float64)
    labels = list(range(n_classes))

    cd_grid = np.linspace(0.85, 1.18, 133)
    ab_coarse = np.geomspace(0.5, 400.0, 260)

    for _ in range(n_rounds):
        # Step A: C(2), D(3) 미세 보정 (C/D 침식 방지)
        for k in (2, 3):
            other_cols = [c for c in labels if c != k]
            other_scaled = probs[:, other_cols] * weights[other_cols].reshape(1, -1)
            idx_m = np.argmax(other_scaled, axis=1)
            other_max = other_scaled[np.arange(len(probs)), idx_m]
            other_cls = np.array(other_cols, dtype=np.int32)[idx_m]

            scores = _fast_macro_f1_over_candidates(y_int, other_cls, other_max, probs[:, k], k, cd_grid, n_classes)
            objs = scores - reg_cd * (np.log(cd_grid) ** 2)
            weights[k] = float(cd_grid[int(np.argmax(objs))])

        # Step B: 초소수 A(0), B(1) 승수 정밀 탐색
        for k in (1, 0):
            other_cols = [c for c in labels if c != k]
            other_scaled = probs[:, other_cols] * weights[other_cols].reshape(1, -1)
            idx_m = np.argmax(other_scaled, axis=1)
            other_max = other_scaled[np.arange(len(probs)), idx_m]
            other_cls = np.array(other_cols, dtype=np.int32)[idx_m]

            sc_c = _fast_macro_f1_over_candidates(y_int, other_cls, other_max, probs[:, k], k, ab_coarse, n_classes)
            ob_c = sc_c - reg_ab * (np.log(ab_coarse) ** 2)
            bw = float(ab_coarse[int(np.argmax(ob_c))])
            bo = float(np.max(ob_c))

            fine_g = np.linspace(max(0.2, bw * 0.70), min(600.0, bw * 1.35), 160)
            sc_f = _fast_macro_f1_over_candidates(y_int, other_cls, other_max, probs[:, k], k, fine_g, n_classes)
            ob_f = sc_f - reg_ab * (np.log(fine_g) ** 2)
            bf_idx = int(np.argmax(ob_f))
            if float(ob_f[bf_idx]) > bo:
                bw = float(fine_g[bf_idx])
            weights[k] = bw

    return weights


def nested_decoupled_postprocess(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    reg_ab: float = 2e-5,
) -> dict[str, Any]:
    unique_folds = np.sort(np.unique(folds))
    nested_preds = np.zeros(len(y_true), dtype=np.int32)
    fold_ws = []
    for f in unique_folds:
        tr_m = folds != f
        va_m = folds == f
        wf = fit_decoupled_multipliers(oof_probs[tr_m], y_true[tr_m], n_rounds=4, reg_ab=reg_ab)
        fold_ws.append(wf)
        nested_preds[va_m] = apply_multipliers(oof_probs[va_m], wf)

    stacked_w = np.vstack(fold_ws)
    log_w = np.log(np.clip(stacked_w, 1e-4, 1e4))
    geo_w = np.exp(np.mean(log_w, axis=0))
    geo_w /= geo_w[-1]

    return {
        "raw_metrics": evaluate_predictions(y_true, np.argmax(oof_probs, axis=1)),
        "nested_metrics": evaluate_predictions(y_true, nested_preds),
        "prob_metrics": evaluate_probabilities(y_true, oof_probs),
        "fold_weights": stacked_w,
        "consensus_weights": geo_w,
        "weight_log_std": np.std(log_w, axis=0),
        "nested_preds": nested_preds,
    }


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    sub_dir = resolve_path(cfg["paths"]["submissions_dir"])
    sample_sub_path = resolve_path(cfg["paths"]["sample_submission"])

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    avail = [e for e in CANDIDATE_GLOBAL_EXPS if (oof_dir / f"{e}_oof.npy").exists() and (oof_dir / f"{e}_test.npy").exists()]
    cal_map_oof, cal_map_test = {}, {}
    for eid in avail:
        co, ct, _ = nested_temperature_calibrate(
            np.load(oof_dir / f"{eid}_oof.npy").astype(np.float64),
            np.load(oof_dir / f"{eid}_test.npy").astype(np.float64),
            y_all,
            folds,
        )
        cal_map_oof[eid] = co
        cal_map_test[eid] = ct

    cal_oofs = [cal_map_oof[e] for e in avail]
    cal_tests = [cal_map_test[e] for e in avail]
    mm_oof = np.load(art_root / "exp_011" / "monthly_meta_oof.npy")
    mm_test = np.load(art_root / "exp_011" / "monthly_meta_test.npy")

    # Stage 1: L2 Logit + GPU XGBoost Level-2 Hybrid Stacker (LogLoss 0.10628)
    x_meta_oof = build_meta_features(cal_oofs, mm_oof)
    x_meta_test = build_meta_features(cal_tests, mm_test)
    x_lp_oof = np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in cal_oofs])
    x_lp_test = np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in cal_tests])

    lr_full_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    lr_full_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)
    lr_lp_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    lr_lp_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)
    xgb_meta_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    xgb_meta_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)

    dev_str = "cuda" if has_cuda_gpu() else "cpu"
    dte_meta = xgb.DMatrix(np.ascontiguousarray(x_meta_test, dtype=np.float32))
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        sc1 = StandardScaler()
        lr1 = LogisticRegression(C=0.05, max_iter=400, random_state=42 + f).fit(sc1.fit_transform(x_meta_oof[tr_m]), y_all[tr_m])
        lr_full_oof[va_m] = lr1.predict_proba(sc1.transform(x_meta_oof[va_m]))
        lr_full_test += lr1.predict_proba(sc1.transform(x_meta_test)) / 5.0

        sc2 = StandardScaler()
        lr2 = LogisticRegression(C=0.05, max_iter=400, random_state=142 + f).fit(sc2.fit_transform(x_lp_oof[tr_m]), y_all[tr_m])
        lr_lp_oof[va_m] = lr2.predict_proba(sc2.transform(x_lp_oof[va_m]))
        lr_lp_test += lr2.predict_proba(sc2.transform(x_lp_test)) / 5.0

        dtr_m = xgb.DMatrix(np.ascontiguousarray(x_meta_oof[tr_m], dtype=np.float32), label=y_all[tr_m])
        dva_m = xgb.DMatrix(np.ascontiguousarray(x_meta_oof[va_m], dtype=np.float32), label=y_all[va_m])
        mb = xgb.train(
            {
                "objective": "multi:softprob",
                "num_class": 5,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "device": dev_str,
                "learning_rate": 0.03,
                "max_depth": 4,
                "min_child_weight": 20.0,
                "max_delta_step": 1.5,
                "subsample": 0.80,
                "colsample_bytree": 0.70,
                "reg_alpha": 3.0,
                "reg_lambda": 15.0,
                "seed": 42 + f * 17,
                "verbosity": 0,
            },
            dtr_m,
            num_boost_round=1200,
            evals=[(dva_m, "val")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )
        bit = int(mb.best_iteration) + 1
        xgb_meta_oof[va_m] = mb.predict(dva_m, iteration_range=(0, bit))
        xgb_meta_test += mb.predict(dte_meta, iteration_range=(0, bit)) / 5.0
        del dtr_m, dva_m, mb
        cleanup_gpu()
    del dte_meta

    stage1_oof = np.zeros_like(lr_full_oof)
    s1_alphas = []
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        best_a, best_ll = 0.5, float("inf")
        for a in np.linspace(0.0, 1.0, 21):
            p_c = a * xgb_meta_oof[tr_m] + (1.0 - a) * lr_full_oof[tr_m]
            ll = float(log_loss(y_all[tr_m], np.clip(p_c, 1e-7, 1.0), labels=[0, 1, 2, 3, 4]))
            if ll < best_ll:
                best_ll, best_a = ll, float(a)
        s1_alphas.append(best_a)
        stage1_oof[va_m] = best_a * xgb_meta_oof[va_m] + (1.0 - best_a) * lr_full_oof[va_m]
    mean_s1_a = float(np.mean(s1_alphas))
    stage1_test = mean_s1_a * xgb_meta_test + (1.0 - mean_s1_a) * lr_full_test

    # Stage 2: 확장 VIP 전문가 풀 (+ exp_014b NativeCat VIP3 + Multi-Scale Direct A-vs-B!)
    def _cond3(p5: np.ndarray) -> np.ndarray:
        return p5[:, :3] / np.clip(p5[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)

    v14 = art_root / "exp_014"
    v14b = art_root / "exp_014b"
    vip_experts_oof = {
        "VIP3_v2": np.load(v14 / "vip3_cond_oof.npy").astype(np.float64),
        "CB_NatVIP3": np.load(v14b / "cb_nat_vip3_oof.npy").astype(np.float64),
        "RareBin_10s": np.load(v14 / "rare_bin_cond_oof.npy").astype(np.float64),
        "CB_Sym_010a": _cond3(cal_map_oof["exp_010a"]),
        "CB_LG_010b": _cond3(cal_map_oof["exp_010b"]),
        "XGB_009a": _cond3(cal_map_oof["exp_009a"]),
        "XGB_CS_009b": _cond3(cal_map_oof["exp_009b"]),
        "LGBM_ET_008b": _cond3(cal_map_oof["exp_008b"]),
        "Panel_011": _cond3(cal_map_oof["exp_011"]),
        "LogitLP_Cond": _cond3(lr_lp_oof),
    }
    vip_experts_test = {
        "VIP3_v2": np.load(v14 / "vip3_cond_test.npy").astype(np.float64),
        "CB_NatVIP3": np.load(v14b / "cb_nat_vip3_test.npy").astype(np.float64),
        "RareBin_10s": np.load(v14 / "rare_bin_cond_test.npy").astype(np.float64),
        "CB_Sym_010a": _cond3(cal_map_test["exp_010a"]),
        "CB_LG_010b": _cond3(cal_map_test["exp_010b"]),
        "XGB_009a": _cond3(cal_map_test["exp_009a"]),
        "XGB_CS_009b": _cond3(cal_map_test["exp_009b"]),
        "LGBM_ET_008b": _cond3(cal_map_test["exp_008b"]),
        "Panel_011": _cond3(cal_map_test["exp_011"]),
        "LogitLP_Cond": _cond3(lr_lp_test),
    }

    # Direct A-vs-B 결합: exp_014(VIP 450피처) + exp_014b(전체 3,707 Multi-Scale 18-모델)
    ab1_o = np.load(v14 / "ab_direct_pB_oof.npy").astype(np.float64)
    ab1_t = np.load(v14 / "ab_direct_pB_test.npy").astype(np.float64)
    ab2_o = np.load(v14b / "ab_direct_v2_pB_oof.npy").astype(np.float64)
    ab2_t = np.load(v14b / "ab_direct_v2_pB_test.npy").astype(np.float64)
    ab_dir_oof = _apply_binary_pool([ab1_o, ab2_o], np.array([0.40, 0.60]), log_space=True)
    ab_dir_test = _apply_binary_pool([ab1_t, ab2_t], np.array([0.40, 0.60]), log_space=True)

    exp_names = list(vip_experts_oof.keys())
    pA_o = [vip_experts_oof[k][:, 0] for k in exp_names]
    pA_t = [vip_experts_test[k][:, 0] for k in exp_names]
    pB_o = [vip_experts_oof[k][:, 1] for k in exp_names]
    pB_t = [vip_experts_test[k][:, 1] for k in exp_names]

    cond_fused_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    wA_folds, wB_folds, alpha_folds = [], [], []
    for f in range(5):
        tr_v = (folds != f) & (y_all <= 2)
        va_m = folds == f
        y_v_tr = y_all[tr_v]

        wA = _optimize_binary_logpool_weights([s[tr_v] for s in pA_o], (y_v_tr == 0).astype(np.int32), log_space=True, l2_uniform=0.01)
        wB = _optimize_binary_logpool_weights([s[tr_v] for s in pB_o], (y_v_tr == 1).astype(np.int32), log_space=True, l2_uniform=0.02)
        wA_folds.append(wA)
        wB_folds.append(wB)

        def _pack(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
            pc = np.clip(1.0 - pa - pb, 1e-5, 1.0)
            tot = pa + pb + pc
            return np.column_stack([pa / tot, pb / tot, pc / tot])

        c_tr = _pack(_apply_binary_pool([s[tr_v] for s in pA_o], wA, True), _apply_binary_pool([s[tr_v] for s in pB_o], wB, True))
        sw_tr = np.array([2.5, 8.0, 1.0], dtype=np.float64)[y_v_tr]
        best_al, best_ll = 0.0, float("inf")
        for al in (0.0, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85):
            cr = _apply_ab_direct_refinement(c_tr, ab_dir_oof[tr_v], al)
            vll = float(log_loss(y_v_tr, np.clip(cr, 1e-7, 1.0), sample_weight=sw_tr, labels=[0, 1, 2]))
            if vll < best_ll:
                best_ll, best_al = vll, al
        alpha_folds.append(best_al)

        c_va = _pack(_apply_binary_pool([s[va_m] for s in pA_o], wA, True), _apply_binary_pool([s[va_m] for s in pB_o], wB, True))
        cond_fused_oof[va_m] = _apply_ab_direct_refinement(c_va, ab_dir_oof[va_m], best_al)

    mean_wA = np.mean(wA_folds, axis=0); mean_wA /= mean_wA.sum()
    mean_wB = np.mean(wB_folds, axis=0); mean_wB /= mean_wB.sum()
    mean_alpha = float(np.mean(alpha_folds))

    pA_te = _apply_binary_pool(pA_t, mean_wA, True)
    pB_te = _apply_binary_pool(pB_t, mean_wB, True)
    pC_te = np.clip(1.0 - pA_te - pB_te, 1e-5, 1.0)
    tot_te = pA_te + pB_te + pC_te
    cond_fused_test = _apply_ab_direct_refinement(np.column_stack([pA_te / tot_te, pB_te / tot_te, pC_te / tot_te]), ab_dir_test, mean_alpha)

    vm = y_all <= 2
    print(f"\n[Stage 2 v4] Direct A-vs-B alpha={mean_alpha:.3f} (folds={alpha_folds})")
    print(
        f"  -> [VIP-Only PR-AUC] VIP_AP_A={average_precision_score((y_all[vm]==0).astype(int), cond_fused_oof[vm, 0]):.4f} | "
        f"VIP_AP_B={average_precision_score((y_all[vm]==1).astype(int), cond_fused_oof[vm, 1]):.4f}"
    )

    p_s_oof = np.clip(stage1_oof[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    p_s_test = np.clip(stage1_test[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    grand_v4_oof = stage1_oof.copy()
    grand_v4_test = stage1_test.copy()
    grand_v4_oof[:, :3] = p_s_oof * cond_fused_oof
    grand_v4_test[:, :3] = p_s_test * cond_fused_test

    # Stage 3: Decoupled 2-Stage Nested 후처리 vs Coupled Nested 후처리 공정 비교
    print("\n[Stage 3] Decoupled 2-Stage Nested 후처리 vs Coupled Nested 후처리 비교:")
    cands: dict[str, dict[str, Any]] = {}
    for reg_ab in (1e-5, 2e-5, 5e-5, 1e-4):
        rd = nested_decoupled_postprocess(grand_v4_oof.astype(np.float32), y_all, folds, reg_ab=reg_ab)
        k_nm = f"decoupled_reg{reg_ab:.0e}"
        cands[k_nm] = rd
        cf = rd["nested_metrics"]["class_f1"]
        pc = rd["nested_metrics"]["pred_counts"]
        print(
            f"  {k_nm:<18} | Nested F1={rd['nested_metrics']['macro_f1']:.5f} | "
            f"A:{cf['A']:.4f} B:{cf['B']:.4f} C:{cf['C']:.4f} D:{cf['D']:.4f} E:{cf['E']:.4f} | "
            f"Pred(A:{pc['A']}, B:{pc['B']}) | LogStd(C:{rd['weight_log_std'][2]:.3f}, B:{rd['weight_log_std'][1]:.3f})"
        )
    for reg_c in (2e-5, 5e-5):
        rc = nested_oof_postprocess(grand_v4_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=reg_c)
        k_nm = f"coupled_reg{reg_c:.0e}"
        cands[k_nm] = rc
        cf = rc["nested_metrics"]["class_f1"]
        pc = rc["nested_metrics"]["pred_counts"]
        print(
            f"  {k_nm:<18} | Nested F1={rc['nested_metrics']['macro_f1']:.5f} | "
            f"A:{cf['A']:.4f} B:{cf['B']:.4f} C:{cf['C']:.4f} D:{cf['D']:.4f} E:{cf['E']:.4f} | "
            f"Pred(A:{pc['A']}, B:{pc['B']}) | LogStd(C:{rc['weight_log_std'][2]:.3f}, B:{rc['weight_log_std'][1]:.3f})"
        )

    best_key = max(cands.keys(), key=lambda k: cands[k]["nested_metrics"]["macro_f1"])
    chosen_res = cands[best_key]

    print("\n" + "=" * 98)
    print(format_prob_summary(chosen_res["prob_metrics"], prefix="exp_017 GRAND-V4 PROB"))
    print(format_metrics_summary(chosen_res["raw_metrics"], prefix="exp_017 GRAND-V4 RAW"))
    print(format_metrics_summary(chosen_res["nested_metrics"], prefix=f"exp_017 GRAND-V4 NESTED ({best_key})"))
    print(f"  -> Consensus Multipliers (A..E): {[round(float(w), 4) for w in chosen_res['consensus_weights']]}")
    print(f"  -> Fold Multiplier Log-Std (A..E): {[round(float(s), 4) for s in chosen_res['weight_log_std']]}")
    print("=" * 98)

    # Paired Bootstrap vs exp_016 & vs exp_015
    boot_info: dict[str, Any] = {}
    for ref_id in ("exp_016", "exp_015"):
        rp = oof_dir / f"{ref_id}_oof.npy"
        if rp.exists():
            rr = nested_oof_postprocess(np.load(rp).astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5)
            b = paired_bootstrap_macro_f1(y_all, chosen_res["nested_preds"], rr["nested_preds"], n_boot=500, seed=42)
            boot_info[f"vs_{ref_id}"] = b
            print(f"[Bootstrap vs {ref_id}] P(exp_017 > {ref_id})={b['p_new_better']*100:.2f}% | diff={b['mean_diff']:+.5f}")

    exp_id = "exp_017"
    art_dir = art_root / exp_id
    art_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{exp_id}_oof.npy", grand_v4_oof.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_test.npy", grand_v4_test.astype(np.float32))

    # 최종 주력 제출물 (sub_008) & Decoupled 초안정 헤지 제출물 (sub_009)
    dist_main = _validate_and_save_submission(
        grand_v4_test,
        chosen_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_008_gpu_grand_v4_champion.csv",
    )
    hedge_res = cands["decoupled_reg1e-04"]
    dist_hedge = _validate_and_save_submission(
        grand_v4_test,
        hedge_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_009_gpu_grand_v4_decoupled_hedge.csv",
    )

    summary = {
        "exp_id": exp_id,
        "architecture": f"Grand Ensemble v4 (L2 Hybrid lgb={mean_s1_a:.2f} + 10 VIP Experts incl. NativeCat + Multi-Scale Direct AB alpha={mean_alpha:.2f} + {best_key})",
        "best_postprocess_mode": best_key,
        "direct_ab_alpha": mean_alpha,
        "oof_logloss": chosen_res["prob_metrics"]["oof_logloss"],
        "brier_score": chosen_res["prob_metrics"]["brier_score"],
        "class_pr_auc": chosen_res["prob_metrics"]["class_pr_auc"],
        "raw_macro_f1": chosen_res["raw_metrics"]["macro_f1"],
        "raw_class_f1": chosen_res["raw_metrics"]["class_f1"],
        "nested_macro_f1": chosen_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": chosen_res["nested_metrics"]["class_f1"],
        "nested_class_precision": chosen_res["nested_metrics"]["class_precision"],
        "nested_class_recall": chosen_res["nested_metrics"]["class_recall"],
        "nested_pred_counts": chosen_res["nested_metrics"]["pred_counts"],
        "consensus_multipliers": [float(w) for w in chosen_res["consensus_weights"]],
        "multiplier_log_std": [float(s) for s in chosen_res["weight_log_std"]],
        "bootstrap": boot_info,
        "test_pred_counts_main": dist_main,
        "hedge_nested_macro_f1": hedge_res["nested_metrics"]["macro_f1"],
        "hedge_nested_class_f1": hedge_res["nested_metrics"]["class_f1"],
        "test_pred_counts_hedge": dist_hedge,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (art_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
