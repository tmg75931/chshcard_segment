"""고정 5-Fold RTX 4060 GPU Ordinal Cumulative XGBoost 학습기 (exp_020b).

고객 세그먼트의 본질적 서열 구조 `E(4) < D(3) < C(2) < B(1) < A(0)`를 활용하여
4개의 누적 이진 분류기:
  - task 0: P(Y in {A,B,C,D})  [Y <= 3]
  - task 1: P(Y in {A,B,C})    [Y <= 2]
  - task 2: P(Y in {A,B})      [Y <= 1]
  - task 3: P(Y == A)          [Y <= 0]
를 GPU QuantileDMatrix로 독립 학습한 뒤, 단조성 보정으로 5-클래스 확률을 복원한다.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.evaluation.metrics import (
    evaluate_predictions,
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
)
from src.evaluation.postprocess import nested_oof_postprocess
from src.features.forensics_and_wide import compute_fold_peer_and_manifold_features
from src.features.vip_and_trajectory import compute_fold_tail_axis_features
from src.models.lgbm_trainer import fit_fold_smoothed_target_encoding, load_feature_matrix
from src.models.xgb_trainer import _select_fold_feature_indices
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, get_recommended_cpu_threads, has_cuda_gpu


def cumulative_probs_to_multiclass(q_probs: np.ndarray) -> np.ndarray:
    """(N, 4) 누적 확률 [P(Y<=3), P(Y<=2), P(Y<=1), P(Y<=0)]을
    단조성 보정 후 (N, 5) 다중 클래스 확률 [A, B, C, D, E]로 변환한다.
    """
    q = np.clip(q_probs.astype(np.float64), 1e-8, 1.0 - 1e-8)
    q0 = q[:, 0]
    q1 = np.minimum(q[:, 1], q0)
    q2 = np.minimum(q[:, 2], q1)
    q3 = np.minimum(q[:, 3], q2)

    p_e = np.maximum(1.0 - q0, 1e-8)
    p_d = np.maximum(q0 - q1, 1e-8)
    p_c = np.maximum(q1 - q2, 1e-8)
    p_b = np.maximum(q2 - q3, 1e-8)
    p_a = np.maximum(q3, 1e-8)

    probs = np.column_stack([p_a, p_b, p_c, p_d, p_e])
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs.astype(np.float32)


def train_ordinal_xgb_cv(
    exp_id: str,
    train_paths: list[Path],
    test_paths: list[Path],
    ref_lgbm_exp_id: str | None = "scout_v3",
    top_k_features: int | None = 950,
    cat_cols_for_te: list[str] | None = None,
    add_tail_axes: bool = True,
    add_peer_manifold: bool = True,
    use_gpu: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    artifacts_dir = art_root / exp_id
    oof_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(processed_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    gpu_ok = use_gpu and has_cuda_gpu()
    device_str = "cuda" if gpu_ok else "cpu"
    print(f"[{exp_id}] Ordinal Cumulative XGBoost({device_str}) Float32 행렬 로드 중...")
    x_all, feat_names = load_feature_matrix(train_paths)
    x_test, feat_names_te = load_feature_matrix(test_paths)
    assert feat_names == feat_names_te
    n_base_feats = x_all.shape[1]

    te_col_indices: list[int] = []
    if cat_cols_for_te:
        name_to_idx = {n: i for i, n in enumerate(feat_names)}
        te_col_indices = [name_to_idx[c] for c in cat_cols_for_te if c in name_to_idx]

    oof_probs = np.zeros((len(y_all), 5), dtype=np.float32)
    test_probs = np.zeros((len(x_test), 5), dtype=np.float32)
    oof_cum = np.zeros((len(y_all), 4), dtype=np.float32)
    test_cum = np.zeros((len(x_test), 4), dtype=np.float32)

    task_thresholds = [3, 2, 1, 0]  # Y <= k
    task_configs = [
        {"lr": 0.03, "max_depth": 7, "min_child_weight": 5.0, "max_delta_step": 1.0, "rounds": 3500, "es": 120},
        {"lr": 0.03, "max_depth": 7, "min_child_weight": 2.0, "max_delta_step": 1.5, "rounds": 3500, "es": 120},
        {"lr": 0.025, "max_depth": 5, "min_child_weight": 0.2, "max_delta_step": 2.5, "rounds": 2500, "es": 100},
        {"lr": 0.025, "max_depth": 5, "min_child_weight": 0.2, "max_delta_step": 2.5, "rounds": 2500, "es": 100},
    ]

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        sel_idx = _select_fold_feature_indices(art_root, ref_lgbm_exp_id, fold_idx, n_base_feats, top_k_features)

        tr_extras: list[np.ndarray] = []
        va_extras: list[np.ndarray] = []
        te_extras: list[np.ndarray] = []

        if te_col_indices:
            tr_te, va_te, test_te = fit_fold_smoothed_target_encoding(
                x_all[tr_idx][:, te_col_indices],
                y_tr,
                x_all[va_idx][:, te_col_indices],
                x_test[:, te_col_indices],
                seed=seed + fold_idx * 43,
            )
            tr_extras.append(tr_te)
            va_extras.append(va_te)
            te_extras.append(test_te)

        if add_tail_axes:
            t_tr, t_va, t_te, _ = compute_fold_tail_axis_features(
                x_all[tr_idx], x_all[va_idx], x_test, feat_names
            )
            if t_tr.shape[1] > 0:
                tr_extras.append(t_tr)
                va_extras.append(t_va)
                te_extras.append(t_te)

        if add_peer_manifold:
            pm_tr, pm_va, pm_te, _ = compute_fold_peer_and_manifold_features(
                x_all[tr_idx], y_tr, x_all[va_idx], x_test, feat_names
            )
            if pm_tr.shape[1] > 0:
                tr_extras.append(pm_tr)
                va_extras.append(pm_va)
                te_extras.append(pm_te)

        x_va_sel = np.hstack([x_all[va_idx][:, sel_idx]] + va_extras) if va_extras else x_all[va_idx][:, sel_idx]
        x_te_sel = np.hstack([x_test[:, sel_idx]] + te_extras) if te_extras else x_test[:, sel_idx]
        del va_extras, te_extras

        all_exist = all(
            (artifacts_dir / f"ord_fold{fold_idx}_t{t_i}.ubj").exists()
            and (artifacts_dir / f"ord_fold{fold_idx}_t{t_i}.ubj").stat().st_size > 2_000
            for t_i in range(4)
        )

        fold_va_q = np.zeros((len(va_idx), 4), dtype=np.float32)
        fold_te_q = np.zeros((len(x_test), 4), dtype=np.float32)

        if all_exist:
            del tr_extras
            dval = xgb.DMatrix(x_va_sel)
            dtest = xgb.DMatrix(x_te_sel)
            for t_i in range(4):
                m_path = artifacts_dir / f"ord_fold{fold_idx}_t{t_i}.ubj"
                bst = xgb.Booster()
                bst.load_model(bytearray(m_path.read_bytes()))
                if gpu_ok:
                    bst.set_param({"device": "cuda"})
                fold_va_q[:, t_i] = bst.predict(dval).astype(np.float32)
                fold_te_q[:, t_i] = bst.predict(dtest).astype(np.float32)
                del bst
            del dval, dtest
            status_tag = "RESUMED"
        else:
            x_tr_sel = np.hstack([x_all[tr_idx][:, sel_idx]] + tr_extras) if tr_extras else x_all[tr_idx][:, sel_idx]
            del tr_extras
            gc.collect()

            for t_i, (thr, tcfg) in enumerate(zip(task_thresholds, task_configs)):
                y_tr_bin = (y_tr <= thr).astype(np.float32)
                y_va_bin = (y_va <= thr).astype(np.float32)

                if gpu_ok:
                    dtrain = xgb.QuantileDMatrix(x_tr_sel, label=y_tr_bin, max_bin=256)
                    dval = xgb.QuantileDMatrix(x_va_sel, label=y_va_bin, ref=dtrain, max_bin=256)
                    dtest = xgb.DMatrix(x_te_sel)
                else:
                    dtrain = xgb.DMatrix(x_tr_sel, label=y_tr_bin)
                    dval = xgb.DMatrix(x_va_sel, label=y_va_bin)
                    dtest = xgb.DMatrix(x_te_sel)

                params = {
                    "objective": "binary:logistic",
                    "eval_metric": "logloss",
                    "tree_method": "hist",
                    "device": device_str,
                    "max_bin": 256,
                    "learning_rate": tcfg["lr"],
                    "max_depth": tcfg["max_depth"],
                    "min_child_weight": tcfg["min_child_weight"],
                    "max_delta_step": tcfg["max_delta_step"],
                    "subsample": 0.80,
                    "colsample_bytree": 0.30,
                    "reg_alpha": 1.5,
                    "reg_lambda": 7.0,
                    "nthread": get_recommended_cpu_threads(max_threads=18),
                    "seed": seed + fold_idx * 41 + t_i * 17,
                    "verbosity": 0,
                }
                bst = xgb.train(
                    params,
                    dtrain,
                    num_boost_round=tcfg["rounds"],
                    evals=[(dval, "val")],
                    early_stopping_rounds=tcfg["es"],
                    verbose_eval=False,
                )
                fold_va_q[:, t_i] = bst.predict(dval).astype(np.float32)
                fold_te_q[:, t_i] = bst.predict(dtest).astype(np.float32)
                m_path = artifacts_dir / f"ord_fold{fold_idx}_t{t_i}.ubj"
                m_path.write_bytes(bytes(bst.save_raw(raw_format="ubj")))
                del dtrain, dval, dtest, bst
                cleanup_gpu()
            del x_tr_sel
            status_tag = "TRAINED"

        oof_cum[va_idx] = fold_va_q
        test_cum += fold_te_q / 5.0
        fold_probs = cumulative_probs_to_multiclass(fold_va_q)
        oof_probs[va_idx] = fold_probs
        test_probs += cumulative_probs_to_multiclass(fold_te_q) / 5.0

        fold_raw_m = evaluate_predictions(y_va, np.argmax(fold_probs, axis=1))
        print(
            f"  [Fold {fold_idx} {status_tag} ({device_str})] "
            f"Raw Macro F1={fold_raw_m['macro_f1']:.5f} | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del x_va_sel, x_te_sel
        cleanup_gpu()

    del x_all, x_test
    gc.collect()

    np.save(oof_dir / f"{exp_id}_oof.npy", oof_probs)
    np.save(oof_dir / f"{exp_id}_test.npy", test_probs)
    np.save(artifacts_dir / "oof_cum.npy", oof_cum)
    np.save(artifacts_dir / "test_cum.npy", test_cum)

    raw_metrics = evaluate_predictions(y_all, np.argmax(oof_probs, axis=1))
    prob_metrics = evaluate_probabilities(y_all, oof_probs)
    nested_res = nested_oof_postprocess(oof_probs, y_all, folds, n_rounds=3)

    summary = {
        "exp_id": exp_id,
        "model": f"OrdinalCumulativeXGB({device_str})",
        "n_raw_features": int(n_base_feats),
        "oof_logloss": prob_metrics["oof_logloss"],
        "ap_A": prob_metrics["class_pr_auc"]["A"],
        "ap_B": prob_metrics["class_pr_auc"]["B"],
        "raw_macro_f1": raw_metrics["macro_f1"],
        "raw_class_f1": raw_metrics["class_f1"],
        "nested_macro_f1": nested_res["nested_metrics"]["macro_f1"],
        "nested_class_f1": nested_res["nested_metrics"]["class_f1"],
        "consensus_weights": nested_res["consensus_weights"].tolist(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (artifacts_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[{exp_id}] Raw    : {format_metrics_summary(raw_metrics)}")
    print(f"[{exp_id}] Prob   : {format_prob_summary(prob_metrics)}")
    print(f"[{exp_id}] Nested : {format_metrics_summary(nested_res['nested_metrics'])}")
    return summary
