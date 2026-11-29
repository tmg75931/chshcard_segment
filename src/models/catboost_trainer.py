"""고정 5-Fold RTX 4060 GPU 가속 CatBoost (`task_type="GPU"` + Native Categoricals) 학습기.

불변 규칙 및 8GB VRAM 안전 설계:
- GPU 가속(`gpu_ram_part=0.75`, `border_count=254`)으로 기존 1.5시간 CPU 학습을 수 분대로 단축하고
  iterations=4500~5000, lr=0.035로 완전 수렴시켜 LogLoss 과소적합을 근본 해소
- 명목형 컬럼 원본 정수 인덱스를 `cat_features`로 직접 전달하여 CatBoost 고유 Ordered Target Statistics 활용
- SymmetricTree 및 Lossguide 정책, 다중 시드, Fold 내부 Tail 축, 체크포인트 Resume 지원
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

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


def _build_catboost_pool(
    x_num: np.ndarray,
    x_cat: np.ndarray | None,
    y: np.ndarray | None = None,
) -> Pool:
    """수치형(float32) + 네이티브 범주형(int32) 결합 CatBoost Pool 생성."""
    if x_cat is None or x_cat.shape[1] == 0:
        return Pool(x_num, label=y)

    # CatBoost Pool은 DataFrame에 int32 범주형 컬럼을 붙일 때 GPU cat_features를 메모리 효율적으로 처리
    n_num = x_num.shape[1]
    n_cat = x_cat.shape[1]
    data_dict: dict[str, np.ndarray] = {f"f{i}": x_num[:, i] for i in range(n_num)}
    cat_col_indices: list[int] = []
    for j in range(n_cat):
        data_dict[f"c{j}"] = np.nan_to_num(x_cat[:, j], nan=-1.0).astype(np.int32)
        cat_col_indices.append(n_num + j)
    df_mixed = pd.DataFrame(data_dict)
    return Pool(df_mixed, label=y, cat_features=cat_col_indices)


def train_catboost_cv(
    exp_id: str,
    train_paths: list[Path],
    test_paths: list[Path],
    ref_lgbm_exp_id: str | None = None,
    top_k_features: int | None = 1000,
    cat_cols_for_te: list[str] | None = None,
    native_cat_cols: list[str] | None = None,
    cb_params: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = (42,),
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
    task_type = "GPU" if gpu_ok else "CPU"
    print(f"[{exp_id}] CatBoost({task_type})용 Float32 행렬 로드 중...")
    x_all, feat_names = load_feature_matrix(train_paths)
    x_test, feat_names_te = load_feature_matrix(test_paths)
    assert feat_names == feat_names_te
    n_base_feats = x_all.shape[1]

    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    te_col_indices = [name_to_idx[c] for c in (cat_cols_for_te or []) if c in name_to_idx]
    native_cat_indices = [name_to_idx[c] for c in (native_cat_cols or []) if c in name_to_idx]
    native_cat_set = set(native_cat_indices)

    default_params: dict[str, Any] = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "task_type": task_type,
        "iterations": 4500 if gpu_ok else 1500,
        "learning_rate": 0.035 if gpu_ok else 0.068,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "random_strength": 1.0,
        "border_count": 128 if gpu_ok else 128,
        "random_seed": seed,
        "early_stopping_rounds": 150 if gpu_ok else 80,
        "verbose": 300,
        "allow_writing_files": False,
    }
    if gpu_ok:
        default_params["gpu_ram_part"] = 0.75
    else:
        default_params["thread_count"] = get_recommended_cpu_threads(max_threads=18)

    if cb_params:
        default_params.update(cb_params)
        if default_params.get("task_type") == "GPU":
            default_params.pop("thread_count", None)
            default_params.setdefault("gpu_ram_part", 0.75)

    oof_probs = np.zeros((len(y_all), 5), dtype=np.float32)
    test_probs = np.zeros((len(x_test), 5), dtype=np.float32)
    best_iters: list[int] = []

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        sel_idx_raw = _select_fold_feature_indices(art_root, ref_lgbm_exp_id, fold_idx, n_base_feats, top_k_features)
        # 네이티브 cat_features로 별도 전달할 컬럼은 수치형 중복 제거
        sel_idx = np.array([i for i in sel_idx_raw if i not in native_cat_set], dtype=np.int64)

        tr_extras: list[np.ndarray] = []
        va_extras: list[np.ndarray] = []
        te_extras: list[np.ndarray] = []

        if te_col_indices:
            tr_te, va_te, test_te = fit_fold_smoothed_target_encoding(
                x_all[tr_idx][:, te_col_indices],
                y_tr,
                x_all[va_idx][:, te_col_indices],
                x_test[:, te_col_indices],
                seed=seed + fold_idx * 29,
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

        x_va_num = np.hstack([x_all[va_idx][:, sel_idx]] + va_extras) if va_extras else x_all[va_idx][:, sel_idx]
        x_te_num = np.hstack([x_test[:, sel_idx]] + te_extras) if te_extras else x_test[:, sel_idx]
        x_va_cat = x_all[va_idx][:, native_cat_indices] if native_cat_indices else None
        x_te_cat = x_test[:, native_cat_indices] if native_cat_indices else None
        del va_extras, te_extras

        fold_val_pred = np.zeros((len(va_idx), 5), dtype=np.float64)
        fold_te_pred = np.zeros((len(x_test), 5), dtype=np.float64)
        seed_iters: list[int] = []

        all_exist = all(
            (artifacts_dir / (f"catboost_fold{fold_idx}.cbm" if si == 0 else f"catboost_fold{fold_idx}_s{si}.cbm")).exists()
            and (
                artifacts_dir / (f"catboost_fold{fold_idx}.cbm" if si == 0 else f"catboost_fold{fold_idx}_s{si}.cbm")
            ).stat().st_size
            > 10_000
            for si in range(len(seeds))
        )

        va_pool = _build_catboost_pool(x_va_num, x_va_cat, y=y_va)
        te_pool = _build_catboost_pool(x_te_num, x_te_cat, y=None)
        del x_va_num, x_te_num, x_va_cat, x_te_cat

        if all_exist:
            del tr_extras
            for si in range(len(seeds)):
                m_path = artifacts_dir / (
                    f"catboost_fold{fold_idx}.cbm" if si == 0 else f"catboost_fold{fold_idx}_s{si}.cbm"
                )
                model = CatBoostClassifier()
                model.load_model(os.path.relpath(m_path, Path.cwd()))
                vp = model.predict_proba(va_pool).astype(np.float64)
                tp = model.predict_proba(te_pool).astype(np.float64)
                vp /= np.clip(vp.sum(axis=1, keepdims=True), 1e-12, None)
                tp /= np.clip(tp.sum(axis=1, keepdims=True), 1e-12, None)
                fold_val_pred += vp / len(seeds)
                fold_te_pred += tp / len(seeds)
                seed_iters.append(int(model.tree_count_))
                del model
            status_tag = "RESUMED"
        else:
            x_tr_num = np.hstack([x_all[tr_idx][:, sel_idx]] + tr_extras) if tr_extras else x_all[tr_idx][:, sel_idx]
            x_tr_cat = x_all[tr_idx][:, native_cat_indices] if native_cat_indices else None
            del tr_extras
            tr_pool = _build_catboost_pool(x_tr_num, x_tr_cat, y=y_tr)
            del x_tr_num, x_tr_cat
            gc.collect()

            for si, s_val in enumerate(seeds):
                m_path = artifacts_dir / (
                    f"catboost_fold{fold_idx}.cbm" if si == 0 else f"catboost_fold{fold_idx}_s{si}.cbm"
                )
                fold_params = dict(default_params)
                fold_params["random_seed"] = int(s_val) + fold_idx * 31 + si * 89
                model = CatBoostClassifier(**fold_params)
                model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
                best_it = int(model.get_best_iteration())
                seed_iters.append(best_it)
                vp = model.predict_proba(va_pool).astype(np.float64)
                tp = model.predict_proba(te_pool).astype(np.float64)
                vp /= np.clip(vp.sum(axis=1, keepdims=True), 1e-12, None)
                tp /= np.clip(tp.sum(axis=1, keepdims=True), 1e-12, None)
                fold_val_pred += vp / len(seeds)
                fold_te_pred += tp / len(seeds)
                model.save_model(os.path.relpath(m_path, Path.cwd()))
                del model
                cleanup_gpu()
            del tr_pool
            status_tag = "TRAINED"

        oof_probs[va_idx] = fold_val_pred.astype(np.float32)
        test_probs += (fold_te_pred / 5.0).astype(np.float32)
        np.save(artifacts_dir / f"fold{fold_idx}_test.npy", fold_te_pred.astype(np.float32))
        best_iters.append(int(round(float(np.mean(seed_iters)))))

        fold_raw_m = evaluate_predictions(y_va, np.argmax(fold_val_pred, axis=1))
        print(
            f"  [Fold {fold_idx} {status_tag} ({task_type})] best_iter={best_iters[-1]} (seeds={len(seeds)}) | "
            f"Raw Macro F1={fold_raw_m['macro_f1']:.5f} | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del va_pool, te_pool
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
        "model_family": f"CatBoost ({task_type})",
        "seeds": list(seeds),
        "native_cat_count": len(native_cat_indices),
        "top_k_features": top_k_features,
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
