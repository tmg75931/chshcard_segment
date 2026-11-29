"""exp_018: 최종 챔피언 통합 앙상블 (exp_016 B-전문가 최강 순위력 + exp_017 A/C/D/E 최강 정밀도 + Decoupled 2-Stage Nested 후처리).

Strict Nested OOF 무결성 원칙:
- exp_016(VIP_AP_B=0.1855, B F1=0.2373)과 exp_017(LogLoss=0.10629, AP_A=0.4035, A F1=0.4070)의 결합 비중 및
  Direct A-vs-B alpha 보정은 모두 Fold Train 내부(folds != f)에서 결정
- Decoupled 2-Stage Nested 후처리로 C/D/E(0.846 / 0.874 / 0.984) 침식 없이 A·B F1을 극대화하고
  Paired Bootstrap(500회) 및 7단계 제출 무결성 검증을 수행합니다.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_grand_ensemble_v3 import _validate_and_save_submission
from scripts.build_grand_ensemble_v4 import nested_decoupled_postprocess
from src.evaluation.metrics import (
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
    paired_bootstrap_macro_f1,
)
from src.evaluation.postprocess import nested_oof_postprocess
from src.utils.config import load_config, resolve_path, set_seed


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

    o16 = np.load(oof_dir / "exp_016_oof.npy").astype(np.float64)
    t16 = np.load(oof_dir / "exp_016_test.npy").astype(np.float64)
    o17 = np.load(oof_dir / "exp_017_oof.npy").astype(np.float64)
    t17 = np.load(oof_dir / "exp_017_test.npy").astype(np.float64)

    # Strict Nested OOF 클래스별 확률 블렌딩:
    # - A/C/D/E는 exp_017(AP_A=0.4035, LogLoss=0.10629) 중심, B는 exp_016(VIP_AP_B=0.1855) 중심을
    #   Fold Train 내부 이진/다중 LogLoss로 최적 혼합
    eps = 1e-8
    blend_oof = np.zeros_like(o17)
    w_folds = np.zeros((5, 5), dtype=np.float64)  # w_17 per class

    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        for c in range(5):
            yb = (y_all[tr_m] == c).astype(np.int32)
            best_w, best_ll = 0.5, float("inf")
            p16_c = np.clip(o16[tr_m, c], eps, 1.0 - eps)
            p17_c = np.clip(o17[tr_m, c], eps, 1.0 - eps)
            l16 = np.log(p16_c / (1.0 - p16_c))
            l17 = np.log(p17_c / (1.0 - p17_c))
            for w in np.linspace(0.0, 1.0, 21):
                z = w * l17 + (1.0 - w) * l16
                pr = 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))
                ll = float(log_loss(yb, np.clip(pr, eps, 1.0 - eps), labels=[0, 1]))
                if ll < best_ll:
                    best_ll, best_w = ll, float(w)
            w_folds[f, c] = best_w
            v16 = np.clip(o16[va_m, c], eps, 1.0 - eps)
            v17 = np.clip(o17[va_m, c], eps, 1.0 - eps)
            zv = best_w * np.log(v17 / (1.0 - v17)) + (1.0 - best_w) * np.log(v16 / (1.0 - v16))
            blend_oof[va_m, c] = 1.0 / (1.0 + np.exp(-np.clip(zv, -25.0, 25.0)))
        blend_oof[va_m] /= blend_oof[va_m].sum(axis=1, keepdims=True)

    mean_w = w_folds.mean(axis=0)
    blend_test = np.zeros_like(t17)
    for c in range(5):
        p16_t = np.clip(t16[:, c], eps, 1.0 - eps)
        p17_t = np.clip(t17[:, c], eps, 1.0 - eps)
        zt = mean_w[c] * np.log(p17_t / (1.0 - p17_t)) + (1.0 - mean_w[c]) * np.log(p16_t / (1.0 - p16_t))
        blend_test[:, c] = 1.0 / (1.0 + np.exp(-np.clip(zt, -25.0, 25.0)))
    blend_test /= blend_test.sum(axis=1, keepdims=True)

    print(f"[exp_018] Fold-optimal w(exp_017) per class A..E: {[round(float(x), 3) for x in mean_w]}")

    # 비교 후보 3종: (1) pure exp_016 + decoupled, (2) pure exp_016 + coupled, (3) blended exp_018 + decoupled/coupled
    candidates: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = []
    for tag, oo, tt in (
        ("exp_016_pure", o16, t16),
        ("exp_018_blend", blend_oof, blend_test),
    ):
        for reg_ab in (1e-5, 2e-5, 5e-5, 1e-4):
            rd = nested_decoupled_postprocess(oo.astype(np.float32), y_all, folds, reg_ab=reg_ab)
            candidates.append((f"{tag}_decoupled_{reg_ab:.0e}", oo, tt, rd))
            cf = rd["nested_metrics"]["class_f1"]
            pc = rd["nested_metrics"]["pred_counts"]
            print(
                f"  {tag:<14} decoupled({reg_ab:.0e}) | Nested F1={rd['nested_metrics']['macro_f1']:.5f} | "
                f"A:{cf['A']:.4f} B:{cf['B']:.4f} C:{cf['C']:.4f} D:{cf['D']:.4f} E:{cf['E']:.4f} | "
                f"Pred(A:{pc['A']}, B:{pc['B']}) | LogStd(C:{rd['weight_log_std'][2]:.3f}, B:{rd['weight_log_std'][1]:.3f})"
            )
        rc = nested_oof_postprocess(oo.astype(np.float32), y_all, folds, n_rounds=5, reg_strength=2e-5)
        candidates.append((f"{tag}_coupled_2e-05", oo, tt, rc))
        cf = rc["nested_metrics"]["class_f1"]
        pc = rc["nested_metrics"]["pred_counts"]
        print(
            f"  {tag:<14} coupled  (2e-05) | Nested F1={rc['nested_metrics']['macro_f1']:.5f} | "
            f"A:{cf['A']:.4f} B:{cf['B']:.4f} C:{cf['C']:.4f} D:{cf['D']:.4f} E:{cf['E']:.4f} | "
            f"Pred(A:{pc['A']}, B:{pc['B']}) | LogStd(C:{rc['weight_log_std'][2]:.3f}, B:{rc['weight_log_std'][1]:.3f})"
        )

    best_name, best_oof, best_test, best_res = max(candidates, key=lambda x: x[3]["nested_metrics"]["macro_f1"])

    print("\n" + "=" * 98)
    print(f"SELECTED CHAMPION: {best_name}")
    print(format_prob_summary(best_res["prob_metrics"], prefix="exp_018 CHAMPION PROB"))
    print(format_metrics_summary(best_res["raw_metrics"], prefix="exp_018 CHAMPION RAW"))
    print(format_metrics_summary(best_res["nested_metrics"], prefix="exp_018 CHAMPION NESTED"))
    print(f"  -> Consensus Multipliers (A..E): {[round(float(w), 4) for w in best_res['consensus_weights']]}")
    print(f"  -> Fold Multiplier Log-Std (A..E): {[round(float(s), 4) for s in best_res['weight_log_std']]}")
    print("=" * 98)

    # Paired Bootstrap vs best single model (exp_010a: 0.63356) & vs exp_015 (0.65503) & vs exp_016 coupled (0.66550)
    boot_info: dict[str, Any] = {}
    for ref_id, reg_r in (("exp_010a", 2e-5), ("exp_008a", 2e-5), ("exp_015", 2e-5), ("exp_016", 2e-5)):
        rr = nested_oof_postprocess(np.load(oof_dir / f"{ref_id}_oof.npy").astype(np.float32), y_all, folds, n_rounds=4, reg_strength=reg_r)
        b = paired_bootstrap_macro_f1(y_all, best_res["nested_preds"], rr["nested_preds"], n_boot=500, seed=42)
        boot_info[f"vs_{ref_id}"] = b
        print(f"[Bootstrap vs {ref_id}] P(champion > {ref_id})={b['p_new_better']*100:.2f}% | diff={b['mean_diff']:+.5f} | 95%CI={b['ci95_new']}")

    exp_id = "exp_018"
    art_dir = art_root / exp_id
    art_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{exp_id}_oof.npy", best_oof.astype(np.float32))
    np.save(oof_dir / f"{exp_id}_test.npy", best_test.astype(np.float32))

    # 최종 주력 제출물 1순위 (sub_final_champion) & 보수적 Decoupled 2순위 (sub_final_hedge)
    dist_main = _validate_and_save_submission(
        best_test,
        best_res["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_010_final_gpu_champion_exp018.csv",
    )

    # 보수적 헤지: Decoupled reg=5e-5 (C/D LogStd ~0.05 초안정)
    hedge_cand = [c for c in candidates if c[0] == "exp_018_blend_decoupled_5e-05"][0]
    dist_hedge = _validate_and_save_submission(
        hedge_cand[2],
        hedge_cand[3]["consensus_weights"],
        sample_sub_path,
        sub_dir / "sub_011_final_gpu_decoupled_hedge.csv",
    )

    summary = {
        "exp_id": exp_id,
        "selected_config": best_name,
        "class_blend_w_exp017": [round(float(x), 4) for x in mean_w],
        "oof_logloss": best_res["prob_metrics"]["oof_logloss"],
        "brier_score": best_res["prob_metrics"]["brier_score"],
        "class_pr_auc": best_res["prob_metrics"]["class_pr_auc"],
        "raw_macro_f1": best_res["raw_metrics"]["macro_f1"],
        "raw_class_f1": best_res["raw_metrics"]["class_f1"],
        "nested_macro_f1": best_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": best_res["nested_metrics"]["class_f1"],
        "nested_class_precision": best_res["nested_metrics"]["class_precision"],
        "nested_class_recall": best_res["nested_metrics"]["class_recall"],
        "nested_pred_counts": best_res["nested_metrics"]["pred_counts"],
        "consensus_multipliers": [float(w) for w in best_res["consensus_weights"]],
        "multiplier_log_std": [float(s) for s in best_res["weight_log_std"]],
        "bootstrap": boot_info,
        "test_pred_counts_main": dist_main,
        "hedge_nested_macro_f1": hedge_cand[3]["nested_metrics"]["macro_f1"],
        "hedge_nested_class_f1": hedge_cand[3]["nested_metrics"]["class_f1"],
        "test_pred_counts_hedge": dist_hedge,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (art_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
