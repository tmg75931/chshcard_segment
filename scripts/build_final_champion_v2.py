"""exp_025: Phase 3 최종 챔피언 앙상블 (exp_024 최강 LogLoss 0.1024 / A·C·D·E + exp_016 최강 VIP B 결합).

Strict Nested OOF 무결성 원칙:
- Fold Train(folds != f) 내부에서만 클래스별 Logit 블렌딩 가중치 탐색 (A/B: AP 기준, C/D/E: LogLoss 기준)
- Coupled & Decoupled Nested OOF 후처리 비교 후 최고 안정성 예측 채택
- Paired Bootstrap (2,000회) vs 기존 챔피언 exp_018 검증 + validate_submission 7단계 검증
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
from src.evaluation.postprocess import apply_multipliers, nested_oof_postprocess
from src.utils.config import load_config, resolve_path, set_seed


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
    exp_dir = art_root / "exp_025"
    exp_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    o24 = np.load(oof_dir / "exp_024_oof.npy").astype(np.float64)
    t24 = np.load(oof_dir / "exp_024_test.npy").astype(np.float64)
    o16 = np.load(oof_dir / "exp_016_oof.npy").astype(np.float64)
    t16 = np.load(oof_dir / "exp_016_test.npy").astype(np.float64)

    eps = 1e-8
    blend_oof = np.zeros_like(o24)
    w_folds = np.zeros((5, 5), dtype=np.float64)

    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        for c in range(5):
            yb = (y_all[tr_m] == c).astype(np.int32)
            p24 = np.clip(o24[tr_m, c], eps, 1.0 - eps)
            p16 = np.clip(o16[tr_m, c], eps, 1.0 - eps)
            l24 = np.log(p24 / (1.0 - p24))
            l16 = np.log(p16 / (1.0 - p16))
            best_w, best_sc = 0.5, -1e9
            for w in np.linspace(0.0, 1.0, 21):
                z = w * l24 + (1.0 - w) * l16
                pr = 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))
                sc = (
                    average_precision_score(yb, pr)
                    if c in (0, 1)
                    else -log_loss(yb, np.clip(pr, eps, 1.0 - eps), labels=[0, 1])
                )
                if sc > best_sc:
                    best_sc, best_w = sc, float(w)
            w_folds[f, c] = best_w
            v24 = np.clip(o24[va_m, c], eps, 1.0 - eps)
            v16 = np.clip(o16[va_m, c], eps, 1.0 - eps)
            zv = best_w * np.log(v24 / (1.0 - v24)) + (1.0 - best_w) * np.log(v16 / (1.0 - v16))
            blend_oof[va_m, c] = 1.0 / (1.0 + np.exp(-np.clip(zv, -25.0, 25.0)))
        blend_oof[va_m] /= blend_oof[va_m].sum(axis=1, keepdims=True)

    mean_w = w_folds.mean(axis=0)
    blend_test = np.zeros_like(t24)
    for c in range(5):
        p24_t = np.clip(t24[:, c], eps, 1.0 - eps)
        p16_t = np.clip(t16[:, c], eps, 1.0 - eps)
        zt = mean_w[c] * np.log(p24_t / (1.0 - p24_t)) + (1.0 - mean_w[c]) * np.log(p16_t / (1.0 - p16_t))
        blend_test[:, c] = 1.0 / (1.0 + np.exp(-np.clip(zt, -25.0, 25.0)))
    blend_test /= blend_test.sum(axis=1, keepdims=True)

    blend_oof_f32 = blend_oof.astype(np.float32)
    blend_test_f32 = blend_test.astype(np.float32)
    np.save(oof_dir / "exp_025_oof.npy", blend_oof_f32)
    np.save(oof_dir / "exp_025_test.npy", blend_test_f32)

    pm = evaluate_probabilities(y_all, blend_oof_f32)
    print("=" * 94)
    print(f"[exp_025] Fold-optimal w(exp_024) per class A..E: {[round(float(x), 3) for x in mean_w]}")
    print(f"[exp_025 Prob] {format_prob_summary(pm)}")

    rc = nested_oof_postprocess(blend_oof_f32, y_all, folds, n_rounds=5, reg_strength=1e-5)
    rd = nested_decoupled_postprocess(blend_oof_f32, y_all, folds, reg_ab=2e-5)
    best_res = rc if rc["nested_metrics"]["macro_f1"] >= rd["nested_metrics"]["macro_f1"] else rd
    mode_name = "coupled_1e-05" if best_res is rc else "decoupled_2e-05"
    print(f"[exp_025 Best ({mode_name})] {format_metrics_summary(best_res['nested_metrics'])}")

    boot_res: dict[str, Any] = {}
    p18_path = oof_dir / "exp_018_oof.npy"
    if p18_path.exists():
        o18 = np.load(p18_path)
        r18 = nested_decoupled_postprocess(o18, y_all, folds, reg_ab=2e-5)
        boot_res = paired_bootstrap_macro_f1(y_all, best_res["nested_preds"], r18["nested_preds"], n_boot=2000, seed=seed)
        print(
            f"[Paired Bootstrap vs exp_018 (2,000회)] "
            f"P(exp_025 > exp_018) = {boot_res['p_new_better']*100:.2f}% | Delta={boot_res['mean_diff']:+.5f}"
        )

    summary = {
        "exp_id": "exp_025",
        "mode": mode_name,
        "w_exp024_per_class": [round(float(x), 4) for x in mean_w],
        "oof_logloss": pm["oof_logloss"],
        "ap_A": pm["class_pr_auc"]["A"],
        "ap_B": pm["class_pr_auc"]["B"],
        "nested_macro_f1": best_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": best_res["nested_metrics"]["class_f1"],
        "nested_pred_counts": best_res["nested_metrics"]["pred_counts"],
        "consensus_weights": best_res["consensus_weights"].tolist(),
        "bootstrap_vs_exp018": boot_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (exp_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sub_path = sub_dir / "sub_013_final_champion_v2_exp025.csv"
    _validate_and_save_submission(blend_test_f32, best_res["consensus_weights"], sample_sub_path, sub_path)


if __name__ == "__main__":
    main()
