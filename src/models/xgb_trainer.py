"""고정 5-Fold RTX 4060 GPU 가속 XGBoost (`device="cuda"` + `QuantileDMatrix`) 학습기.

불변 규칙 및 8GB VRAM 안전 설계:
- CUDA GPU 사용 가능 시 `tree_method="hist"` + `device="cuda"` + `QuantileDMatrix`로 VRAM을 2~3배 절약하며 고속 수렴
- 피처 선택, 층화 타겟 인코딩, Extreme-Tail 축, Cost-Sensitive Prior-Odds 역보정은 모두 Fold Train 내부 전용
- 다중 시드 배깅(`seeds`), Fold별 Gain 중요도 저장(`fold{f}_gains.npy`), 체크포인트 Resume 지원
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
from src.models.lgbm_trainer import (
    fit_fold_smoothed_target_encoding,
    load_feature_matrix,
    prior_recalibrate_multiclass,
)
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, get_recommended_cpu_threads, has_cuda_gpu


def _select_fold_feature_indices(
    art_root: Path,
    ref_lgbm_exp_id: str | None,
    fold_idx: int,
    n_base_feats: int,
    top_k_features: int | None,
) -> np.ndarray:
    """Fold 내부 무누수 피처 선택 (ref_lgbm_exp_id가 없거나 top_k가 None이면 전체 피처 유지)."""
    if ref_lgbm_exp_id is None or top_k_features is None or top_k_features >= n_base_feats:
        return np.arange(n_base_feats, dtype=np.int64)

    ref_dir = art_root / ref_lgbm_exp_id
    gains_npy = ref_dir / f"fold{fold_idx}_gains.npy"
    if not gains_npy.exists():
        return np.arange(n_base_feats, dtype=np.int64)

    ref_g = np.load(gains_npy)
    ref_gains = np.zeros(n_base_feats, dtype=np.float64)
    copy_len = min(len(ref_g), n_base_feats)
    ref_gains[:copy_len] = ref_g[:copy_len]

    exp1_gains_npy = art_root / "exp_001" / f"fold{fold_idx}_gains.npy"
    if exp1_gains_npy.exists() and n_base_feats >= 2060:
        g1 = np.load(exp1_gains_npy)[:2060]
        g1_norm = g1 / (g1.sum() + 1e-9)
        g_ref_norm = ref_gains / (ref_gains.sum() + 1e-9)
        ref_gains[:2060] = np.maximum(g1_norm, g_ref_norm[:2060])
        ref_gains[2060:] = g_ref_norm[2060:]

    # 신규 파생 피처(copy_len 이후)는 아직 Gain이 0이므로 반드시 포함하여 보존
    if copy_len < n_base_feats:
        new_idx = np.arange(copy_len, n_base_feats, dtype=np.int64)
        rem_k = max(1, top_k_features - len(new_idx))
        old_sel = np.argsort(ref_gains[:copy_len])[::-1][:rem_k]
        return np.sort(np.concatenate([old_sel, new_idx]))

    return np.sort(np.argsort(ref_gains)[::-1][:top_k_features])


def train_xgb_cv(
    exp_id: str,
    train_paths: list[Path],
    test_paths: list[Path],
    ref_lgbm_exp_id: str | None = None,
    top_k_features: int | None = 1500,
    cat_cols_for_te: list[str] | None = None,
    xgb_params: dict[str, Any] | None = None,
    num_boost_round: int = 3500,
    early_stopping_rounds: int = 120,
    seeds: tuple[int, ...] = (42,),
    sample_weight_power: float = 0.0,
    add_tail_axes: bool = True,
    add_peer_manifold: bool = False,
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
    print(f"[{exp_id}] XGBoost({device_str})용 Float32 행렬 로드 중...")
    x_all, feat_names = load_feature_matrix(train_paths)
    x_test, feat_names_te = load_feature_matrix(test_paths)
    assert feat_names == feat_names_te
    n_base_feats = x_all.shape[1]

    te_col_indices: list[int] = []
    if cat_cols_for_te:
        name_to_idx = {n: i for i, n in enumerate(feat_names)}
        te_col_indices = [name_to_idx[c] for c in cat_cols_for_te if c in name_to_idx]

    default_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": 5,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": device_str,
        "max_bin": 256,
        "learning_rate": 0.025,
        "max_depth": 7,
        "min_child_weight": 0.05,
        "max_delta_step": 2.5,
        "subsample": 0.80,
        "colsample_bytree": 0.30,
        "reg_alpha": 1.5,
        "reg_lambda": 6.0,
        "nthread": get_recommended_cpu_threads(max_threads=18),
        "seed": seed,
        "verbosity": 0,
    }
    if xgb_params:
        default_params.update(xgb_params)

    oof_probs = np.zeros((len(y_all), 5), dtype=np.float32)
    test_probs = np.zeros((len(x_test), 5), dtype=np.float32)
    best_iters: list[int] = []
    max_bin_val = int(default_params.get("max_bin", 256))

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
                seed=seed + fold_idx * 19,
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

        cls_cnts = np.bincount(y_tr, minlength=5).astype(np.float64)
        true_priors = cls_cnts / cls_cnts.sum()
        tr_weights = None
        eff_priors = true_priors
        if sample_weight_power > 0.0:
            inv_w = (len(y_tr) / (5.0 * np.maximum(cls_cnts, 1.0))) ** sample_weight_power
            tr_weights = inv_w[y_tr].astype(np.float32)
            eff_w = cls_cnts * inv_w
            eff_priors = eff_w / eff_w.sum()

        fold_val_pred = np.zeros((len(va_idx), 5), dtype=np.float64)
        fold_te_pred = np.zeros((len(x_test), 5), dtype=np.float64)
        full_raw_gains = np.zeros(n_base_feats, dtype=np.float64)
        seed_iters: list[int] = []

        all_exist = all(
            (artifacts_dir / (f"xgb_fold{fold_idx}.ubj" if si == 0 else f"xgb_fold{fold_idx}_s{si}.ubj")).exists()
            and (
                artifacts_dir / (f"xgb_fold{fold_idx}.ubj" if si == 0 else f"xgb_fold{fold_idx}_s{si}.ubj")
            ).stat().st_size
            > 10_000
            for si in range(len(seeds))
        )

        if all_exist:
            del tr_extras
            dval = xgb.DMatrix(x_va_sel)
            dtest = xgb.DMatrix(x_te_sel)
            for si in range(len(seeds)):
                m_path = artifacts_dir / (f"xgb_fold{fold_idx}.ubj" if si == 0 else f"xgb_fold{fold_idx}_s{si}.ubj")
                bst = xgb.Booster()
                bst.load_model(bytearray(m_path.read_bytes()))
                bst.set_param({"device": device_str})
                vp = bst.predict(dval).astype(np.float32)
                tp = bst.predict(dtest).astype(np.float32)
                if sample_weight_power > 0.0:
                    vp = prior_recalibrate_multiclass(vp, true_priors, eff_priors)
                    tp = prior_recalibrate_multiclass(tp, true_priors, eff_priors)
                fold_val_pred += vp / len(seeds)
                fold_te_pred += tp / len(seeds)
                seed_iters.append(int(bst.num_boosted_rounds()))
                score_map = bst.get_score(importance_type="total_gain")
                for k_name, g_val in score_map.items():
                    f_pos = int(k_name[1:])
                    if f_pos < len(sel_idx):
                        full_raw_gains[sel_idx[f_pos]] += float(g_val) / len(seeds)
                del bst
            del dval, dtest
            status_tag = "RESUMED"
        else:
            x_tr_sel = np.hstack([x_all[tr_idx][:, sel_idx]] + tr_extras) if tr_extras else x_all[tr_idx][:, sel_idx]
            del tr_extras
            gc.collect()

            # 8GB VRAM 안전: QuantileDMatrix로 GPU 히스토그램 메모리 2~3배 절감
            dtrain = xgb.QuantileDMatrix(x_tr_sel, label=y_tr, weight=tr_weights, max_bin=max_bin_val)
            dval = xgb.QuantileDMatrix(x_va_sel, label=y_va, ref=dtrain, max_bin=max_bin_val)
            del x_tr_sel
            gc.collect()

            for si, s_val in enumerate(seeds):
                m_path = artifacts_dir / (f"xgb_fold{fold_idx}.ubj" if si == 0 else f"xgb_fold{fold_idx}_s{si}.ubj")
                fold_params = dict(default_params)
                fold_params["seed"] = int(s_val) + fold_idx * 23 + si * 97

                bst = xgb.train(
                    fold_params,
                    dtrain,
                    num_boost_round=num_boost_round,
                    evals=[(dval, "val")],
                    early_stopping_rounds=early_stopping_rounds,
                    verbose_eval=300,
                )
                best_it = int(bst.best_iteration) + 1
                seed_iters.append(best_it)

                vp = bst.predict(dval, iteration_range=(0, best_it)).astype(np.float32)
                dtest = xgb.DMatrix(x_te_sel)
                tp = bst.predict(dtest, iteration_range=(0, best_it)).astype(np.float32)
                del dtest

                if sample_weight_power > 0.0:
                    vp = prior_recalibrate_multiclass(vp, true_priors, eff_priors)
                    tp = prior_recalibrate_multiclass(tp, true_priors, eff_priors)
                fold_val_pred += vp / len(seeds)
                fold_te_pred += tp / len(seeds)

                bst_sliced = bst[:best_it]
                m_path.write_bytes(bytes(bst_sliced.save_raw(raw_format="ubj")))
                score_map = bst_sliced.get_score(importance_type="total_gain")
                for k_name, g_val in score_map.items():
                    f_pos = int(k_name[1:])
                    if f_pos < len(sel_idx):
                        full_raw_gains[sel_idx[f_pos]] += float(g_val) / len(seeds)
                del bst, bst_sliced
                cleanup_gpu()

            del dtrain, dval
            status_tag = "TRAINED"

        oof_probs[va_idx] = fold_val_pred.astype(np.float32)
        test_probs += (fold_te_pred / 5.0).astype(np.float32)
        np.save(artifacts_dir / f"fold{fold_idx}_test.npy", fold_te_pred.astype(np.float32))
        best_iters.append(int(round(float(np.mean(seed_iters)))))
        np.save(artifacts_dir / f"fold{fold_idx}_gains.npy", full_raw_gains)

        fold_raw_m = evaluate_predictions(y_va, np.argmax(fold_val_pred, axis=1))
        print(
            f"  [Fold {fold_idx} {status_tag} ({device_str})] best_iter={best_iters[-1]} (seeds={len(seeds)}) | "
            f"Raw Macro F1={fold_raw_m['macro_f1']:.5f} | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del x_va_sel, x_te_sel
        cleanup_gpu()

    del x_all, x_test
    cleanup_gpu()

    oof_path = oof_dir / f"{exp_id}_oof.npy"
    test_path = oof_dir / f"{exp_id}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    post_res = nested_oof_postprocess(oof_probs, y_all, folds, n_rounds=4, reg_strength=2e-5)
    prob_res = evaluate_probabilities(y_all, oof_probs)
    print("\n" + "=" * 92)
    print(format_prob_summary(prob_res, prefix=f"{exp_id} PROB OOF"))
    print(format_metrics_summary(post_res["raw_metrics"], prefix=f"{exp_id} RAW OOF"))
    print(format_metrics_summary(post_res["nested_metrics"], prefix=f"{exp_id} NESTED-POST OOF"))
    print("=" * 92)

    summary = {
        "exp_id": exp_id,
        "model_family": f"XGBoost ({device_str})",
        "seeds": list(seeds),
        "top_k_features": top_k_features,
        "sample_weight_power": sample_weight_power,
        "best_iterations": best_iters,
        "oof_logloss": prob_res["oof_logloss"],
        "brier_score": prob_res["brier_score"],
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
