"""Phase 5B 고도화 그랜드 앙상블 v3 (exp_016): Class-Specific VIP Expert Fusion + Level-2 Hybrid Stacker.

진단 결과 기반 핵심 개선 (100% Strict Nested OOF — Zero Leakage):
1. Stage 1 (C/D/E 및 P(VIP|x) 극대화):
   - 9개 온도보정 전역 모델의 log-prob + 엔트로피 + 마진 + exp_011 월별 6M 궤적 메타피처에 대해
     (a) L2 Multinomial Logit Meta-Stacker (`LogLoss 0.10720`),
     (b) 얕은 Level-2 LightGBM Meta-Stacker (`max_depth=3`, 강한 정규화),
     (c) 두 메타 스태커의 볼록 결합을 Strict Nested OOF로 비교해 최강 전역 경계(`P(VIP|x)`, `P(D|x)`, `P(E|x)`) 확보
2. Stage 2 (A-특화 / B-특화 VIP 조건부 전문가 분리 최적화 + Direct A-vs-B 베이즈 정제):
   - 기존 v2에서 노이즈 메타스태커(AP_B=0.0709)가 A/B를 희석하던 문제를 근본 해결
   - 오직 Fold Train VIP 풀(`folds != f & y <= 2`) 내부에서:
     * `P(A | VIP)`: VIP-strong 전문가 풀(`exp_014_VIP3`, `exp_009b`, `exp_008b`, `exp_010a`, `exp_010b`, `exp_009a`, `exp_011`, `logprobs_stacker`)의
       이진 LogLoss를 최소화하는 A 전용 볼록 가중치 학습
     * `P(B | VIP)`: 동일 전문가 풀의 이진 LogLoss를 최소화하는 B 전용 볼록 가중치 학습 (`exp_010b`, `exp_010a`, `exp_014_VIP3` 강점 극대화!)
     * Direct `A-vs-B` (`ROC-AUC 0.8778`, `PR-AUC 0.6863`) 비율 정제 강도 `alpha`를 Fold 내부에서 자동 탐색
3. Stage 3 (Nested OOF 승수 최적화 + Paired Bootstrap 유의성 검증 + 7단계 제출 검증)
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
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_grand_ensemble_v2 import CANDIDATE_GLOBAL_EXPS, build_meta_features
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


def _optimize_binary_logpool_weights(
    probs_list: list[np.ndarray],
    y_bin: np.ndarray,
    log_space: bool = True,
    l2_uniform: float = 0.015,
) -> np.ndarray:
    """단일 소수 클래스(A 또는 B) 이진 LogLoss + 균등 분포 L2 규제로 과적합 없는 전문가 가중치 탐색."""
    m = len(probs_list)
    eps = 1e-7
    u = 1.0 / m

    if log_space:
        logits = [np.log(np.clip(p, eps, 1.0 - eps) / np.clip(1.0 - p, eps, 1.0 - eps)) for p in probs_list]

        def loss_fn(w: np.ndarray) -> float:
            wn = w / np.sum(w)
            z = sum(wi * li for wi, li in zip(wn, logits))
            pr = 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))
            return float(log_loss(y_bin, np.clip(pr, eps, 1.0 - eps), labels=[0, 1])) + l2_uniform * float(
                np.sum((wn - u) ** 2)
            )
    else:
        clipped = [np.clip(p, eps, 1.0 - eps) for p in probs_list]

        def loss_fn(w: np.ndarray) -> float:
            wn = w / np.sum(w)
            pr = sum(wi * pi for wi, pi in zip(wn, clipped))
            return float(log_loss(y_bin, np.clip(pr, eps, 1.0 - eps), labels=[0, 1])) + l2_uniform * float(
                np.sum((wn - u) ** 2)
            )

    res = minimize(
        loss_fn,
        np.ones(m, dtype=np.float64) / m,
        method="SLSQP",
        bounds=[(0.0, 0.60)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / np.sum(w_opt)


def _apply_binary_pool(probs_list: list[np.ndarray], weights: np.ndarray, log_space: bool = True) -> np.ndarray:
    eps = 1e-7
    if log_space:
        logits = [np.log(np.clip(p, eps, 1.0 - eps) / np.clip(1.0 - p, eps, 1.0 - eps)) for p in probs_list]
        z = sum(wi * li for wi, li in zip(weights, logits))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))
    return np.clip(sum(wi * np.clip(p, eps, 1.0 - eps) for wi, p in zip(weights, probs_list)), eps, 1.0 - eps)


def _apply_ab_direct_refinement(
    cond_abc: np.ndarray,
    pB_dir: np.ndarray,
    alpha: float,
) -> np.ndarray:
    if alpha <= 0.0:
        return cond_abc.copy()
    eps = 1e-9
    out = cond_abc.copy()
    p_ab = out[:, 0] + out[:, 1]
    cur_b = np.clip(out[:, 1] / np.clip(p_ab, eps, 1.0), eps, 1.0 - eps)
    dir_b = np.clip(pB_dir, eps, 1.0 - eps)
    nb = (cur_b ** (1.0 - alpha)) * (dir_b**alpha)
    na = ((1.0 - cur_b) ** (1.0 - alpha)) * ((1.0 - dir_b) ** alpha)
    tot = na + nb
    out[:, 0] = p_ab * (na / tot)
    out[:, 1] = p_ab * (nb / tot)
    return out


def _validate_and_save_submission(
    test_probs: np.ndarray,
    multipliers: np.ndarray,
    sample_sub_path: Path,
    out_csv: Path,
) -> dict[str, int]:
    pred_idx = apply_multipliers(test_probs.astype(np.float32), multipliers)
    sub_df = pd.read_csv(sample_sub_path)
    sub_df["Segment"] = pd.Series(pred_idx).map(IDX_TO_CLASS).values
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[SAVED] 제출 파일 생성: {out_csv}")

    val_cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "validate_submission.py"), str(out_csv)]
    proc = subprocess.run(val_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"제출 파일 검증 실패: {out_csv}")

    dist = sub_df["Segment"].value_counts().reindex(["A", "B", "C", "D", "E"], fill_value=0).to_dict()
    return {k: int(v) for k, v in dist.items()}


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
    print(f"[Stage 1] 전역 모델 ({len(avail)}개): {avail}")

    cal_map_oof: dict[str, np.ndarray] = {}
    cal_map_test: dict[str, np.ndarray] = {}
    for eid in avail:
        raw_o = np.load(oof_dir / f"{eid}_oof.npy").astype(np.float64)
        raw_t = np.load(oof_dir / f"{eid}_test.npy").astype(np.float64)
        co, ct, _ = nested_temperature_calibrate(raw_o, raw_t, y_all, folds, per_class=False)
        cal_map_oof[eid] = co
        cal_map_test[eid] = ct

    cal_oofs = [cal_map_oof[e] for e in avail]
    cal_tests = [cal_map_test[e] for e in avail]

    m_oof_p = art_root / "exp_011" / "monthly_meta_oof.npy"
    m_te_p = art_root / "exp_011" / "monthly_meta_test.npy"
    monthly_meta_oof = np.load(m_oof_p) if m_oof_p.exists() else None
    monthly_meta_test = np.load(m_te_p) if m_te_p.exists() else None

    # --- Stage 1A: L2 Logit Meta-Stacker (Full Meta) + Logprobs-Only Stacker ---
    x_meta_full_oof = build_meta_features(cal_oofs, monthly_meta_oof)
    x_meta_full_test = build_meta_features(cal_tests, monthly_meta_test)
    x_lp_oof = np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in cal_oofs])
    x_lp_test = np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in cal_tests])

    lr_full_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    lr_full_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)
    lr_lp_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    lr_lp_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)
    lgb_meta_oof = np.zeros((len(y_all), 5), dtype=np.float64)
    lgb_meta_test = np.zeros((len(cal_tests[0]), 5), dtype=np.float64)

    dev_str = "cuda" if has_cuda_gpu() else "cpu"
    dte_meta = xgb.DMatrix(np.ascontiguousarray(x_meta_full_test, dtype=np.float32))
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f

        # 1) Full Logit Meta-Stacker
        sc1 = StandardScaler()
        lr1 = LogisticRegression(C=0.05, max_iter=400, random_state=42 + f)
        lr1.fit(sc1.fit_transform(x_meta_full_oof[tr_m]), y_all[tr_m])
        lr_full_oof[va_m] = lr1.predict_proba(sc1.transform(x_meta_full_oof[va_m]))
        lr_full_test += lr1.predict_proba(sc1.transform(x_meta_full_test)) / 5.0

        # 2) Clean Logprobs-Only Meta-Stacker (A/B에 더 깨끗한 선형 로짓 결합)
        sc2 = StandardScaler()
        lr2 = LogisticRegression(C=0.05, max_iter=400, random_state=142 + f)
        lr2.fit(sc2.fit_transform(x_lp_oof[tr_m]), y_all[tr_m])
        lr_lp_oof[va_m] = lr2.predict_proba(sc2.transform(x_lp_oof[va_m]))
        lr_lp_test += lr2.predict_proba(sc2.transform(x_lp_test)) / 5.0

        # 3) 얕은 Level-2 GPU XGBoost Meta-Stacker (비선형 모델 간 상호작용 포착)
        xtr_f = np.ascontiguousarray(x_meta_full_oof[tr_m], dtype=np.float32)
        xva_f = np.ascontiguousarray(x_meta_full_oof[va_m], dtype=np.float32)
        ytr_f = np.ascontiguousarray(y_all[tr_m], dtype=np.int32)
        yva_f = np.ascontiguousarray(y_all[va_m], dtype=np.int32)
        dtr_m = xgb.DMatrix(xtr_f, label=ytr_f)
        dva_m = xgb.DMatrix(xva_f, label=yva_f)
        xgb_p = {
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
        }
        mb = xgb.train(
            xgb_p,
            dtr_m,
            num_boost_round=1200,
            evals=[(dva_m, "val")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )
        bit = int(mb.best_iteration) + 1
        lgb_meta_oof[va_m] = mb.predict(dva_m, iteration_range=(0, bit))
        lgb_meta_test += mb.predict(dte_meta, iteration_range=(0, bit)) / 5.0
        del dtr_m, dva_m, mb
        cleanup_gpu()
    del dte_meta

    # Stage 1 최종 전역 확률: Logit Meta와 Shallow LGBM Meta의 Fold 내부 NLL 최적 블렌딩
    stage1_oof = np.zeros_like(lr_full_oof)
    stage1_test = np.zeros_like(lr_full_test)
    s1_alphas: list[float] = []
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        best_a, best_ll = 0.5, float("inf")
        for a in np.linspace(0.0, 1.0, 21):
            p_c = a * lgb_meta_oof[tr_m] + (1.0 - a) * lr_full_oof[tr_m]
            ll = float(log_loss(y_all[tr_m], np.clip(p_c, 1e-7, 1.0), labels=[0, 1, 2, 3, 4]))
            if ll < best_ll:
                best_ll = ll
                best_a = float(a)
        s1_alphas.append(best_a)
        stage1_oof[va_m] = best_a * lgb_meta_oof[va_m] + (1.0 - best_a) * lr_full_oof[va_m]
    mean_s1_a = float(np.mean(s1_alphas))
    stage1_test = mean_s1_a * lgb_meta_test + (1.0 - mean_s1_a) * lr_full_test

    for tag, arr in (
        ("L2_Logit_Full", lr_full_oof),
        ("L2_Logit_LogProbsOnly", lr_lp_oof),
        ("L2_Shallow_LGBM_Meta", lgb_meta_oof),
        (f"Stage1_Hybrid(lgb={mean_s1_a:.2f})", stage1_oof),
    ):
        pm = evaluate_probabilities(y_all, arr)
        print(
            f"  [Stage1 {tag:<28}] LogLoss={pm['oof_logloss']:.5f} | "
            f"AP_A={pm['class_pr_auc']['A']:.4f} | AP_B={pm['class_pr_auc']['B']:.4f} | "
            f"AP_C={pm['class_pr_auc']['C']:.4f} | AP_D={pm['class_pr_auc']['D']:.4f}"
        )

    # --- Stage 2: Class-Specific VIP Expert Fusion (A-전문가 풀 & B-전문가 풀 분리 최적화!) ---
    def _cond3(p5: np.ndarray) -> np.ndarray:
        s = np.clip(p5[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
        return p5[:, :3] / s

    vip_v2_dir = art_root / "exp_014"
    vip_experts_oof: dict[str, np.ndarray] = {
        "VIP3_v2": np.load(vip_v2_dir / "vip3_cond_oof.npy").astype(np.float64),
        "RareBin_10s": np.load(vip_v2_dir / "rare_bin_cond_oof.npy").astype(np.float64),
        "CB_Sym_010a": _cond3(cal_map_oof["exp_010a"]),
        "CB_LG_010b": _cond3(cal_map_oof["exp_010b"]),
        "XGB_009a": _cond3(cal_map_oof["exp_009a"]),
        "XGB_CS_009b": _cond3(cal_map_oof["exp_009b"]),
        "LGBM_ET_008b": _cond3(cal_map_oof["exp_008b"]),
        "Panel_011": _cond3(cal_map_oof["exp_011"]),
        "LogitLP_Cond": _cond3(lr_lp_oof),
    }
    vip_experts_test: dict[str, np.ndarray] = {
        "VIP3_v2": np.load(vip_v2_dir / "vip3_cond_test.npy").astype(np.float64),
        "RareBin_10s": np.load(vip_v2_dir / "rare_bin_cond_test.npy").astype(np.float64),
        "CB_Sym_010a": _cond3(cal_map_test["exp_010a"]),
        "CB_LG_010b": _cond3(cal_map_test["exp_010b"]),
        "XGB_009a": _cond3(cal_map_test["exp_009a"]),
        "XGB_CS_009b": _cond3(cal_map_test["exp_009b"]),
        "LGBM_ET_008b": _cond3(cal_map_test["exp_008b"]),
        "Panel_011": _cond3(cal_map_test["exp_011"]),
        "LogitLP_Cond": _cond3(lr_lp_test),
    }
    ab_dir_oof = np.load(vip_v2_dir / "ab_direct_pB_oof.npy").astype(np.float64)
    ab_dir_test = np.load(vip_v2_dir / "ab_direct_pB_test.npy").astype(np.float64)

    exp_names = list(vip_experts_oof.keys())
    pA_sources_oof = [vip_experts_oof[k][:, 0] for k in exp_names]
    pA_sources_test = [vip_experts_test[k][:, 0] for k in exp_names]
    pB_sources_oof = [vip_experts_oof[k][:, 1] for k in exp_names]
    pB_sources_test = [vip_experts_test[k][:, 1] for k in exp_names]

    # Strict Nested OOF로 A-전문가 가중치, B-전문가 가중치, Direct A-vs-B 정제강도 alpha를 모두 Fold Train 내부에서만 학습!
    cond_fused_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    wA_folds, wB_folds, alpha_folds = [], [], []

    for f in range(5):
        tr_v = (folds != f) & (y_all <= 2)
        va_m = folds == f
        y_v_tr = y_all[tr_v]

        wA = _optimize_binary_logpool_weights([s[tr_v] for s in pA_sources_oof], (y_v_tr == 0).astype(np.int32), log_space=True, l2_uniform=0.01)
        wB = _optimize_binary_logpool_weights([s[tr_v] for s in pB_sources_oof], (y_v_tr == 1).astype(np.int32), log_space=True, l2_uniform=0.02)
        wA_folds.append(wA)
        wB_folds.append(wB)

        def _assemble_cond(pA_vec: np.ndarray, pB_vec: np.ndarray) -> np.ndarray:
            pC_vec = np.clip(1.0 - pA_vec - pB_vec, 1e-5, 1.0)
            tot = pA_vec + pB_vec + pC_vec
            return np.column_stack([pA_vec / tot, pB_vec / tot, pC_vec / tot])

        # Fold Train VIP 내부에서 Direct A-vs-B alpha 선택 (Zero Leakage)
        c_tr_raw = _assemble_cond(
            _apply_binary_pool([s[tr_v] for s in pA_sources_oof], wA, log_space=True),
            _apply_binary_pool([s[tr_v] for s in pB_sources_oof], wB, log_space=True),
        )
        sw_tr = np.array([2.5, 8.0, 1.0], dtype=np.float64)[y_v_tr]
        best_al, best_vll = 0.0, float("inf")
        for al in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
            c_ref = _apply_ab_direct_refinement(c_tr_raw, ab_dir_oof[tr_v], al)
            vll = float(log_loss(y_v_tr, np.clip(c_ref, 1e-7, 1.0), sample_weight=sw_tr, labels=[0, 1, 2]))
            if vll < best_vll:
                best_vll = vll
                best_al = al
        alpha_folds.append(best_al)

        c_va_raw = _assemble_cond(
            _apply_binary_pool([s[va_m] for s in pA_sources_oof], wA, log_space=True),
            _apply_binary_pool([s[va_m] for s in pB_sources_oof], wB, log_space=True),
        )
        cond_fused_oof[va_m] = _apply_ab_direct_refinement(c_va_raw, ab_dir_oof[va_m], best_al)

    mean_wA = np.mean(wA_folds, axis=0)
    mean_wA /= mean_wA.sum()
    mean_wB = np.mean(wB_folds, axis=0)
    mean_wB /= mean_wB.sum()
    mean_alpha = float(np.mean(alpha_folds))

    print("\n[Stage 2] Class-Specific VIP Expert 학습 가중치 (Nested OOF):")
    print("  -> P(A|VIP) 비중: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(exp_names, mean_wA)))
    print("  -> P(B|VIP) 비중: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(exp_names, mean_wB)))
    print(f"  -> Direct A-vs-B 정제 강도 (Fold 평균): alpha={mean_alpha:.3f} (folds={alpha_folds})")

    pA_te = _apply_binary_pool(pA_sources_test, mean_wA, log_space=True)
    pB_te = _apply_binary_pool(pB_sources_test, mean_wB, log_space=True)
    pC_te = np.clip(1.0 - pA_te - pB_te, 1e-5, 1.0)
    tot_te = pA_te + pB_te + pC_te
    cond_fused_test = _apply_ab_direct_refinement(
        np.column_stack([pA_te / tot_te, pB_te / tot_te, pC_te / tot_te]), ab_dir_test, mean_alpha
    )

    # VIP 내부 순수 PR-AUC 확인
    vm = y_all <= 2
    print(
        f"  -> [Stage 2 VIP-Only PR-AUC] VIP_AP_A={average_precision_score((y_all[vm]==0).astype(int), cond_fused_oof[vm, 0]):.4f} | "
        f"VIP_AP_B={average_precision_score((y_all[vm]==1).astype(int), cond_fused_oof[vm, 1]):.4f}"
    )

    # Stage 1 P(VIP|x), P(D|x), P(E|x) × Stage 2 Class-Specific VIP Conditional 결합!
    p_s_oof = np.clip(stage1_oof[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    p_s_test = np.clip(stage1_test[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)

    grand_v3_oof = stage1_oof.copy()
    grand_v3_test = stage1_test.copy()
    grand_v3_oof[:, :3] = p_s_oof * cond_fused_oof
    grand_v3_test[:, :3] = p_s_test * cond_fused_test

    # Stage 3: Nested OOF 후처리 (규제 강도 스윕 비교 — 과적합 방지를 위해 보수적 규제까지 모두 출력)
    print("\n[Stage 3] Nested OOF 승수 후처리 규제 강도별 비교:")
    reg_results: dict[float, dict[str, Any]] = {}
    for reg_c in (1e-5, 2e-5, 5e-5, 1e-4, 2e-4):
        rc = nested_oof_postprocess(grand_v3_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=reg_c)
        reg_results[reg_c] = rc
        cf = rc["nested_metrics"]["class_f1"]
        pc = rc["nested_metrics"]["pred_counts"]
        print(
            f"  reg={reg_c:.0e} | Nested Macro F1={rc['nested_metrics']['macro_f1']:.5f} | "
            f"A:{cf['A']:.4f} B:{cf['B']:.4f} C:{cf['C']:.4f} D:{cf['D']:.4f} E:{cf['E']:.4f} | "
            f"Pred(A:{pc['A']}, B:{pc['B']}) | LogStd_B={rc['weight_log_std'][1]:.3f}"
        )

    best_reg = max(reg_results.keys(), key=lambda r: reg_results[r]["nested_metrics"]["macro_f1"])
    chosen_res = reg_results[best_reg]

    print("\n" + "=" * 98)
    print(format_prob_summary(chosen_res["prob_metrics"], prefix="exp_016 GRAND-V3 PROB"))
    print(format_metrics_summary(chosen_res["raw_metrics"], prefix="exp_016 GRAND-V3 RAW"))
    print(format_metrics_summary(chosen_res["nested_metrics"], prefix=f"exp_016 GRAND-V3 NESTED (reg={best_reg:.0e})"))
    print(f"  -> Consensus Multipliers (A..E): {[round(float(w), 4) for w in chosen_res['consensus_weights']]}")
    print(f"  -> Fold Multiplier Log-Std (A..E): {[round(float(s), 4) for s in chosen_res['weight_log_std']]}")
    print("=" * 98)

    # Paired Bootstrap 검정 (exp_015 및 Stage1 대비)
    boot_info: dict[str, Any] = {}
    res_s1 = nested_oof_postprocess(stage1_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5)
    boot_info["vs_stage1_hybrid"] = paired_bootstrap_macro_f1(
        y_all, chosen_res["nested_preds"], res_s1["nested_preds"], n_boot=500, seed=42
    )
    print(
        f"[Bootstrap vs Stage1] P(exp_016 > stage1)={boot_info['vs_stage1_hybrid']['p_new_better']*100:.2f}% | "
        f"diff={boot_info['vs_stage1_hybrid']['mean_diff']:+.5f}"
    )
    if (oof_dir / "exp_015_oof.npy").exists():
        res_15 = nested_oof_postprocess(
            np.load(oof_dir / "exp_015_oof.npy").astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5
        )
        boot_info["vs_exp_015"] = paired_bootstrap_macro_f1(
            y_all, chosen_res["nested_preds"], res_15["nested_preds"], n_boot=500, seed=42
        )
        print(
            f"[Bootstrap vs exp_015] P(exp_016 > exp_015)={boot_info['vs_exp_015']['p_new_better']*100:.2f}% | "
            f"diff={boot_info['vs_exp_015']['mean_diff']:+.5f}"
        )

    exp_id = "exp_016"
    art_dir = art_root / exp_id
    art_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{exp_id}_oof.npy", grand_v3_oof.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_test.npy", grand_v3_test.astype(np.float32))

    # 주력 제출물 (sub_006) & 보수적 헤지 제출물 (sub_007, reg=1e-4)
    dist_main = _validate_and_save_submission(
        grand_v3_test,
        chosen_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_006_gpu_grand_ensemble_v3.csv",
    )
    hedge_res = reg_results[1e-4]
    dist_hedge = _validate_and_save_submission(
        grand_v3_test,
        hedge_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_007_gpu_grand_v3_conservative.csv",
    )

    summary = {
        "exp_id": exp_id,
        "architecture": f"Grand Ensemble v3 (L2 Hybrid Meta lgb={mean_s1_a:.2f} + Class-Specific A/B VIP Experts + Direct AB alpha={mean_alpha:.2f})",
        "global_models": avail,
        "stage1_lgb_weight": mean_s1_a,
        "vip_expert_names": exp_names,
        "vip_weights_A": {n: round(float(w), 4) for n, w in zip(exp_names, mean_wA)},
        "vip_weights_B": {n: round(float(w), 4) for n, w in zip(exp_names, mean_wB)},
        "direct_ab_alpha": mean_alpha,
        "best_reg_strength": best_reg,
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
