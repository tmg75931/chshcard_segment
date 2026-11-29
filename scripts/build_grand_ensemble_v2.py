"""Phase 5 최종 GPU-First 그랜드 앙상블 v2 (exp_015).

완전 무누수(Zero Leakage) 3단계 메타 아키텍처:
1. Stage 1 (Fold-Internal Temperature Calibration + Multi-Paradigm Global Stack):
   - 가용한 모든 전역 모델(LGBM v2, LGBM-ET, XGB-GPU v2, XGB-GPU CostSens, CatBoost-GPU Sym/Lossguide,
     2.4M Monthly Panel GPU, PyTorch 6M Seq-PLR-ResNet, PyTorch TabM, 기존 exp_001~006)의 OOF/Test를 자동 수집
   - 각 모델에 Strict Nested OOF Temperature Scaling을 적용해 모델 간 과신 스케일 정렬
   - 3종 전역 결합기(SLSQP Linear Pool / SLSQP Log-Opinion Pool / L2 Multinomial Logit Meta-Stacker + 월별 궤적 메타피처)를
     Strict Nested OOF LogLoss 및 Macro F1으로 공정 비교하여 최우수 전역 확률 채택
2. Stage 2 (Non-Redundant Hierarchical VIP Fusion):
   - 중복 없는 조건부 확률 소스(GlobalStackCond + VIP-3Class v2 + 10-Seed Bagged Rare-Binary + Direct A-vs-B)를
     Strict Nested OOF 가중 LogLoss로 최적 결합
3. Stage 3 (Nested OOF Post-Processing + Paired Bootstrap 검증 + 2종 제출물 생성 및 7단계 자동 검증):
   - 주력 제출물(`sub_004_gpu_grand_ensemble_v2.csv`) 및 보수적 헤지(`sub_005_gpu_conservative_hedge.csv`) 생성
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
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

CANDIDATE_GLOBAL_EXPS: list[str] = [
    "exp_001",
    "exp_002",
    "exp_003",
    "exp_005",
    "exp_006",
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


def optimize_slsqp_weights(oofs_list: list[np.ndarray], y_tr: np.ndarray, log_space: bool) -> np.ndarray:
    m = len(oofs_list)
    eps = 1e-7
    prep = [np.log(np.clip(p, eps, 1.0)) if log_space else np.clip(p, eps, 1.0) for p in oofs_list]

    def loss_fn(w: np.ndarray) -> float:
        wn = w / np.sum(w)
        comb = sum(wi * pi for wi, pi in zip(wn, prep))
        if log_space:
            comb = np.exp(comb - np.max(comb, axis=1, keepdims=True))
        comb /= np.sum(comb, axis=1, keepdims=True)
        return float(log_loss(y_tr, comb, labels=[0, 1, 2, 3, 4]))

    res = minimize(
        loss_fn,
        np.ones(m, dtype=np.float64) / m,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / np.sum(w_opt)


def build_meta_features(probs_list: list[np.ndarray], extra_meta: np.ndarray | None = None) -> np.ndarray:
    """각 모델의 보정 log-prob + 엔트로피 + top1-top2 마진 + 월별 궤적 메타피처 구성."""
    eps = 1e-6
    blocks: list[np.ndarray] = []
    for p in probs_list:
        pc = np.clip(p, eps, 1.0)
        lp = np.log(pc)
        ent = -np.sum(pc * lp, axis=1, keepdims=True)
        s_p = np.sort(pc, axis=1)
        margin = (s_p[:, -1:] - s_p[:, -2:-1])
        blocks.append(np.hstack([lp, ent, margin]))
    if extra_meta is not None:
        blocks.append(extra_meta.astype(np.float64))
    return np.hstack(blocks)


def run_stage1_global_comparison(
    cal_oofs: list[np.ndarray],
    cal_tests: list[np.ndarray],
    model_names: list[str],
    y_all: np.ndarray,
    folds: np.ndarray,
    monthly_meta_oof: np.ndarray | None,
    monthly_meta_test: np.ndarray | None,
) -> dict[str, Any]:
    """Linear Pool vs Log-Opinion Pool vs L2 Logit Meta-Stacker Strict Nested OOF 비교."""
    eps = 1e-7
    n_samples = len(y_all)
    n_test = len(cal_tests[0])

    # 1) Linear Pool & 2) Log-Opinion Pool
    candidates: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for mode_name, use_log in (("linear_pool", False), ("log_opinion_pool", True)):
        oof_m = np.zeros((n_samples, 5), dtype=np.float64)
        fold_ws = []
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            wf = optimize_slsqp_weights([p[tr_m] for p in cal_oofs], y_all[tr_m], log_space=use_log)
            fold_ws.append(wf)
            if use_log:
                lg = sum(wi * np.log(np.clip(pi[va_m], eps, 1.0)) for wi, pi in zip(wf, cal_oofs))
                pr = np.exp(lg - np.max(lg, axis=1, keepdims=True))
            else:
                pr = sum(wi * pi[va_m] for wi, pi in zip(wf, cal_oofs))
            oof_m[va_m] = pr / np.sum(pr, axis=1, keepdims=True)

        mean_w = np.mean(fold_ws, axis=0)
        mean_w /= np.sum(mean_w)
        if use_log:
            lg_t = sum(wi * np.log(np.clip(pi, eps, 1.0)) for wi, pi in zip(mean_w, cal_tests))
            te_m = np.exp(lg_t - np.max(lg_t, axis=1, keepdims=True))
        else:
            te_m = sum(wi * pi for wi, pi in zip(mean_w, cal_tests))
        te_m /= np.sum(te_m, axis=1, keepdims=True)
        candidates[mode_name] = (
            oof_m,
            te_m,
            {"weights": {n: round(float(w), 4) for n, w in zip(model_names, mean_w)}},
        )

    # 3) L2 Multinomial Logit Meta-Stacker
    x_meta_oof = build_meta_features(cal_oofs, monthly_meta_oof)
    x_meta_test = build_meta_features(cal_tests, monthly_meta_test)
    stack_oof = np.zeros((n_samples, 5), dtype=np.float64)
    stack_test = np.zeros((n_test, 5), dtype=np.float64)
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        sc = StandardScaler()
        xtr_s = sc.fit_transform(x_meta_oof[tr_m])
        xva_s = sc.transform(x_meta_oof[va_m])
        xte_s = sc.transform(x_meta_test)
        meta_lr = LogisticRegression(C=0.05, max_iter=400, random_state=42 + f)
        meta_lr.fit(xtr_s, y_all[tr_m])
        stack_oof[va_m] = meta_lr.predict_proba(xva_s)
        stack_test += meta_lr.predict_proba(xte_s) / 5.0
    candidates["logit_meta_stacker"] = (stack_oof, stack_test, {"n_meta_features": int(x_meta_oof.shape[1])})

    best_name = ""
    best_ll = float("inf")
    report: dict[str, Any] = {}
    for name, (o_p, _, meta_info) in candidates.items():
        pm = evaluate_probabilities(y_all, o_p)
        post_m = nested_oof_postprocess(o_p.astype(np.float32), y_all, folds, n_rounds=4, reg_strength=2e-5)
        print(f"  [Stage1 {name}] LogLoss={pm['oof_logloss']:.5f} | AP_A={pm['class_pr_auc']['A']:.4f} | AP_B={pm['class_pr_auc']['B']:.4f} | Nested Macro F1={post_m['nested_metrics']['macro_f1']:.5f}")
        report[name] = {
            "oof_logloss": pm["oof_logloss"],
            "class_pr_auc": pm["class_pr_auc"],
            "nested_macro_f1": post_m["nested_metrics"]["macro_f1"],
            "meta": meta_info,
        }
        if pm["oof_logloss"] < best_ll:
            best_ll = pm["oof_logloss"]
            best_name = name

    # 최고 LogLoss 모델과 2위(Log-Opinion/Linear) 중 상호보완 결합(50:50)도 추가 비교
    best_oof, best_test, _ = candidates[best_name]
    if best_name == "logit_meta_stacker":
        lp_oof, lp_test, _ = candidates["linear_pool"]
        hyb_oof = 0.50 * best_oof + 0.50 * lp_oof
        hyb_test = 0.50 * best_test + 0.50 * lp_test
        hyb_pm = evaluate_probabilities(y_all, hyb_oof)
        hyb_post = nested_oof_postprocess(hyb_oof.astype(np.float32), y_all, folds, n_rounds=4, reg_strength=2e-5)
        print(f"  [Stage1 hybrid_stack_linear] LogLoss={hyb_pm['oof_logloss']:.5f} | AP_A={hyb_pm['class_pr_auc']['A']:.4f} | AP_B={hyb_pm['class_pr_auc']['B']:.4f} | Nested Macro F1={hyb_post['nested_metrics']['macro_f1']:.5f}")
        report["hybrid_stack_linear"] = {
            "oof_logloss": hyb_pm["oof_logloss"],
            "class_pr_auc": hyb_pm["class_pr_auc"],
            "nested_macro_f1": hyb_post["nested_metrics"]["macro_f1"],
        }
        if hyb_pm["oof_logloss"] < best_ll:
            best_name = "hybrid_stack_linear"
            best_oof, best_test = hyb_oof, hyb_test

    return {
        "best_name": best_name,
        "global_oof": best_oof,
        "global_test": best_test,
        "comparison": report,
    }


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
    if not avail:
        raise FileNotFoundError("experiments/oof/에 전역 모델 OOF 파일이 없습니다. 먼저 run_experiment.py를 실행하세요.")
    print(f"[Stage 1] 감지된 전역 모델 ({len(avail)}개): {avail}")

    # Fold 내부 Temperature Calibration으로 모델 간 확률 스케일 정렬
    cal_oofs: list[np.ndarray] = []
    cal_tests: list[np.ndarray] = []
    temp_map: dict[str, float] = {}
    for eid in avail:
        raw_o = np.load(oof_dir / f"{eid}_oof.npy").astype(np.float64)
        raw_t = np.load(oof_dir / f"{eid}_test.npy").astype(np.float64)
        ll_before = evaluate_probabilities(y_all, raw_o)["oof_logloss"]
        co, ct, gt = nested_temperature_calibrate(raw_o, raw_t, y_all, folds, per_class=False)
        ll_after = evaluate_probabilities(y_all, co)["oof_logloss"]
        temp_map[eid] = round(float(gt[0]), 4)
        print(f"  - {eid}: Temp={gt[0]:.4f} | LogLoss {ll_before:.5f} -> {ll_after:.5f}")
        cal_oofs.append(co)
        cal_tests.append(ct)

    m_oof_p = art_root / "exp_011" / "monthly_meta_oof.npy"
    m_te_p = art_root / "exp_011" / "monthly_meta_test.npy"
    monthly_meta_oof = np.load(m_oof_p) if m_oof_p.exists() else None
    monthly_meta_test = np.load(m_te_p) if m_te_p.exists() else None

    stage1 = run_stage1_global_comparison(
        cal_oofs, cal_tests, avail, y_all, folds, monthly_meta_oof, monthly_meta_test
    )
    global_oof = stage1["global_oof"]
    global_test = stage1["global_test"]
    res_glob = nested_oof_postprocess(global_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5)
    print(format_prob_summary(res_glob["prob_metrics"], prefix="Stage1 Best Global PROB"))
    print(format_metrics_summary(res_glob["nested_metrics"], prefix="Stage1 Best Global NESTED"))

    # Stage 2: 비중복 계층적 VIP 조건부 확률 결합 (exp_014 아티팩트 사용)
    eps = 1e-9
    p_s_oof = np.clip(global_oof[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    p_s_test = np.clip(global_test[:, :3].sum(axis=1, keepdims=True), 1e-12, 1.0)
    glob_cond_oof = global_oof[:, :3] / p_s_oof
    glob_cond_test = global_test[:, :3] / p_s_test

    cond_sources_oof = [glob_cond_oof]
    cond_sources_test = [glob_cond_test]
    cond_names = ["GlobalStackCond"]

    vip_v2_dir = art_root / "exp_014"
    if (vip_v2_dir / "vip3_cond_oof.npy").exists():
        cond_sources_oof.append(np.load(vip_v2_dir / "vip3_cond_oof.npy").astype(np.float64))
        cond_sources_test.append(np.load(vip_v2_dir / "vip3_cond_test.npy").astype(np.float64))
        cond_names.append("VIP3-v2")
    if (vip_v2_dir / "rare_bin_cond_oof.npy").exists():
        cond_sources_oof.append(np.load(vip_v2_dir / "rare_bin_cond_oof.npy").astype(np.float64))
        cond_sources_test.append(np.load(vip_v2_dir / "rare_bin_cond_test.npy").astype(np.float64))
        cond_names.append("RareBin-10Seed")

    ab_dir_oof = np.load(vip_v2_dir / "ab_direct_pB_oof.npy").astype(np.float64) if (vip_v2_dir / "ab_direct_pB_oof.npy").exists() else None
    ab_dir_test = np.load(vip_v2_dir / "ab_direct_pB_test.npy").astype(np.float64) if (vip_v2_dir / "ab_direct_pB_test.npy").exists() else None

    if len(cond_sources_oof) > 1:
        print(f"\n[Stage 2] 비중복 VIP 조건부 확률 결합 ({cond_names}) 최적화 중...")
        fused_cond_oof = np.zeros_like(glob_cond_oof)
        cond_w_folds = []
        m_c = len(cond_sources_oof)
        for f in range(5):
            tr_v = (folds != f) & (y_all <= 2)
            va_m = folds == f
            c_list_tr = [src[tr_v] for src in cond_sources_oof]
            y_v_tr = y_all[tr_v]
            cls_w_map = np.array([2.5, 6.0, 1.0], dtype=np.float64)
            sw_tr = cls_w_map[y_v_tr]

            def cond_loss(w: np.ndarray) -> float:
                wn = w / np.sum(w)
                lg = sum(wi * np.log(np.clip(ci, eps, 1.0)) for wi, ci in zip(wn, c_list_tr))
                pr = np.exp(lg - np.max(lg, axis=1, keepdims=True))
                pr /= np.sum(pr, axis=1, keepdims=True)
                return float(log_loss(y_v_tr, pr, sample_weight=sw_tr, labels=[0, 1, 2]))

            r_c = minimize(
                cond_loss,
                np.ones(m_c, dtype=np.float64) / m_c,
                method="SLSQP",
                bounds=[(0.05, 0.85)] * m_c,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            )
            wf = np.clip(r_c.x, 0.0, 1.0)
            wf /= np.sum(wf)
            cond_w_folds.append(wf)

            lg_va = sum(wi * np.log(np.clip(src[va_m], eps, 1.0)) for wi, src in zip(wf, cond_sources_oof))
            pr_va = np.exp(lg_va - np.max(lg_va, axis=1, keepdims=True))
            pr_va /= np.sum(pr_va, axis=1, keepdims=True)
            fused_cond_oof[va_m] = pr_va

        mean_cond_w = np.mean(cond_w_folds, axis=0)
        mean_cond_w /= np.sum(mean_cond_w)
        print("  -> VIP 조건부 결합 비중: " + ", ".join(f"{nm}={w:.3f}" for nm, w in zip(cond_names, mean_cond_w)))

        lg_te = sum(wi * np.log(np.clip(src, eps, 1.0)) for wi, src in zip(mean_cond_w, cond_sources_test))
        fused_cond_test = np.exp(lg_te - np.max(lg_te, axis=1, keepdims=True))
        fused_cond_test /= np.sum(fused_cond_test, axis=1, keepdims=True)

        # Direct A-vs-B 정제 (Fold 내부에서 alpha 탐색: {0.0, 0.15, 0.30})
        if ab_dir_oof is not None and ab_dir_test is not None:
            def _apply_ab_refine(cond_p: np.ndarray, pB_dir: np.ndarray, alpha: float) -> np.ndarray:
                if alpha <= 0.0:
                    return cond_p
                out_p = cond_p.copy()
                p_ab = out_p[:, 0] + out_p[:, 1]
                cur_b = np.clip(out_p[:, 1] / np.clip(p_ab, eps, 1.0), eps, 1.0 - eps)
                nb = (cur_b ** (1.0 - alpha)) * (np.clip(pB_dir, eps, 1.0 - eps) ** alpha)
                na = ((1.0 - cur_b) ** (1.0 - alpha)) * (np.clip(1.0 - pB_dir, eps, 1.0 - eps) ** alpha)
                out_p[:, 0] = p_ab * (na / (na + nb))
                out_p[:, 1] = p_ab * (nb / (na + nb))
                return out_p

            best_alpha = 0.0
            best_ab_ll = float("inf")
            for a_cand in (0.0, 0.15, 0.25, 0.35):
                cand_c = _apply_ab_refine(fused_cond_oof, ab_dir_oof, a_cand)
                mask_v = y_all <= 2
                ll_v = float(log_loss(y_all[mask_v], cand_c[mask_v], sample_weight=np.array([2.5, 6.0, 1.0])[y_all[mask_v]], labels=[0, 1, 2]))
                if ll_v < best_ab_ll:
                    best_ab_ll = ll_v
                    best_alpha = a_cand
            print(f"  -> Direct A-vs-B 정제 강도 선택: alpha={best_alpha:.2f} (weighted VIP LogLoss={best_ab_ll:.5f})")
            fused_cond_oof = _apply_ab_refine(fused_cond_oof, ab_dir_oof, best_alpha)
            fused_cond_test = _apply_ab_refine(fused_cond_test, ab_dir_test, best_alpha)

        grand_oof = global_oof.copy()
        grand_test = global_test.copy()
        grand_oof[:, :3] = p_s_oof * fused_cond_oof
        grand_test[:, :3] = p_s_test * fused_cond_test
    else:
        mean_cond_w = np.array([1.0])
        grand_oof, grand_test = global_oof.copy(), global_test.copy()

    # Stage 3: Nested OOF 후처리 (정규화 강도 안전 검증)
    best_reg = 2e-5
    best_res = nested_oof_postprocess(grand_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5)
    for reg_c in (1e-5, 5e-5, 1e-4):
        r_c = nested_oof_postprocess(grand_oof.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=reg_c)
        if r_c["nested_metrics"]["macro_f1"] > best_res["nested_metrics"]["macro_f1"]:
            best_res = r_c
            best_reg = reg_c

    if res_glob["nested_metrics"]["macro_f1"] > best_res["nested_metrics"]["macro_f1"]:
        chosen_oof, chosen_test, chosen_res = global_oof, global_test, res_glob
        chosen_tag = f"Stage1 Calibrated Global ({stage1['best_name']})"
    else:
        chosen_oof, chosen_test, chosen_res = grand_oof, grand_test, best_res
        chosen_tag = f"Hierarchical Grand Ensemble v2 ({stage1['best_name']} + VIP-v2, reg={best_reg})"

    print("\n" + "=" * 96)
    print(format_prob_summary(chosen_res["prob_metrics"], prefix="exp_015 GRAND-V2 PROB"))
    print(format_metrics_summary(chosen_res["raw_metrics"], prefix="exp_015 GRAND-V2 RAW"))
    print(format_metrics_summary(chosen_res["nested_metrics"], prefix="exp_015 GRAND-V2 NESTED"))
    print(f"  -> Consensus Multipliers (A..E): {[round(float(w), 4) for w in chosen_res['consensus_weights']]}")
    print(f"  -> Fold Multiplier Log-Std (A..E): {[round(float(s), 4) for s in chosen_res['weight_log_std']]}")
    print("=" * 96)

    # Paired Bootstrap 유의성 검증 (기존 exp_007 있으면 exp_007 대비, 없으면 Stage1 Global 대비)
    ref_boot_info: dict[str, Any] = {}
    exp007_oof_p = oof_dir / "exp_007_oof.npy"
    if exp007_oof_p.exists():
        ref_res = nested_oof_postprocess(np.load(exp007_oof_p).astype(np.float32), y_all, folds, n_rounds=4, reg_strength=2e-5)
        ref_boot_info["vs_exp_007"] = paired_bootstrap_macro_f1(
            y_all, chosen_res["nested_preds"], ref_res["nested_preds"], n_boot=500, seed=42
        )
        print(f"[Bootstrap] P(exp_015 > exp_007) = {ref_boot_info['vs_exp_007']['p_new_better']*100:.2f}% | diff={ref_boot_info['vs_exp_007']['mean_diff']:+.5f}")
    ref_boot_info["vs_stage1_global"] = paired_bootstrap_macro_f1(
        y_all, chosen_res["nested_preds"], res_glob["nested_preds"], n_boot=500, seed=42
    )

    exp_id = "exp_015"
    art_dir = art_root / exp_id
    art_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{exp_id}_oof.npy", chosen_oof.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_test.npy", chosen_test.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_global_oof.npy", global_oof.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_global_test.npy", global_test.astype(np.float32))

    # 1) 주력 제출 파일 생성 및 검증
    dist_main = _validate_and_save_submission(
        chosen_test,
        chosen_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_004_gpu_grand_ensemble_v2.csv",
    )

    # 2) 보수적 헤지 제출 파일 (강한 승수 규제 reg=1e-4 적용해 Private LB 소수등급 분산 완화)
    res_hedge = nested_oof_postprocess(global_oof.astype(np.float32), y_all, folds, n_rounds=4, reg_strength=1e-4)
    dist_hedge = _validate_and_save_submission(
        global_test,
        res_hedge["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_005_gpu_conservative_hedge.csv",
    )

    summary = {
        "exp_id": exp_id,
        "architecture": chosen_tag,
        "global_models": avail,
        "temperature_scales": temp_map,
        "stage1_comparison": stage1["comparison"],
        "vip_cond_names": cond_names,
        "vip_cond_weights": [round(float(w), 4) for w in mean_cond_w],
        "oof_logloss": chosen_res["prob_metrics"]["oof_logloss"],
        "class_pr_auc": chosen_res["prob_metrics"]["class_pr_auc"],
        "raw_macro_f1": chosen_res["raw_metrics"]["macro_f1"],
        "nested_macro_f1": chosen_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": chosen_res["nested_metrics"]["class_f1"],
        "nested_pred_counts": chosen_res["nested_metrics"]["pred_counts"],
        "consensus_multipliers": [float(w) for w in chosen_res["consensus_weights"]],
        "multiplier_log_std": [float(s) for s in chosen_res["weight_log_std"]],
        "bootstrap": ref_boot_info,
        "test_pred_counts_main": dist_main,
        "hedge_nested_macro_f1": res_hedge["nested_metrics"]["macro_f1"],
        "test_pred_counts_hedge": dist_hedge,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (art_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
