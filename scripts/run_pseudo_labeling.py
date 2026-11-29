"""Phase D: Fold 완전 격리 High-Confidence Soft Pseudo-Labeling (exp_023a/b/c).

절대 무누수 원칙 (Strict Fold-Isolated Pseudo-Labeling):
- Fold f 모델 학습에 투입할 Test Pseudo-Label은 오직 Fold f 전용 Teacher 모델
  (Validation Fold f를 단 1번도 보지 않은 `folds != f` 학습 모델의 `fold{f}_test.npy`)에서만 생성한다.
- 초소수 클래스(A, B)는 Pseudo-Labeling에서 완전 제외(`allowed_classes={2, 3, 4}`)하며,
  3개 Teacher 모두 argmax가 일치하고 평균 확률 >= 0.96인 고신뢰 Test 샘플만 `weight=0.5`로 투입한다.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def select_fold_isolated_pseudo_labels(
    teacher_fold_probs: list[np.ndarray],
    conf_threshold: float = 0.96,
    allowed_classes: tuple[int, ...] = (2, 3, 4),
) -> tuple[np.ndarray, np.ndarray]:
    """단일 Fold의 순수 Teacher Test 예측 리스트를 받아 고신뢰 Pseudo-Label 마스크와 라벨을 반환."""
    assert len(teacher_fold_probs) >= 1
    avg_p = np.mean([p.astype(np.float64) for p in teacher_fold_probs], axis=0)
    pred_cls = np.argmax(avg_p, axis=1).astype(np.int32)
    max_p = np.max(avg_p, axis=1)

    agree = np.ones(len(avg_p), dtype=bool)
    for p in teacher_fold_probs:
        agree &= np.argmax(p, axis=1) == pred_cls

    in_allowed = np.isin(pred_cls, allowed_classes)
    mask = agree & in_allowed & (max_p >= conf_threshold)
    return mask, pred_cls[mask]


def _load_fold_teacher_probs(art_root: Path, teacher_ids: list[str], fold_idx: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for tid in teacher_ids:
        fp = art_root / tid / f"fold{fold_idx}_test.npy"
        if fp.exists():
            out.append(np.load(fp))
    if not out:
        raise FileNotFoundError(f"Fold {fold_idx} Teacher Test 예측({teacher_ids})이 존재하지 않습니다.")
    return out


def run_pl_models(
    teacher_ids: list[str] | None = None,
    conf_threshold: float = 0.96,
    pl_weight: float = 0.50,
    models_to_run: tuple[str, ...] = ("exp_023a", "exp_023b", "exp_023c"),
) -> dict[str, dict[str, Any]]:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])

    if teacher_ids is None:
        teacher_ids = ["exp_019a", "exp_020a", "exp_021a"]

    with (proc_dir / "base_feature_meta.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    cat_cols = base_meta.get("categorical_cols", [])

    folds_df = pd.read_parquet(proc_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int32)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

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
    n_base_feats = x_all.shape[1]

    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    te_col_indices = [name_to_idx[c] for c in cat_cols if c in name_to_idx]
    native_cat_indices = list(te_col_indices)
    native_cat_set = set(native_cat_indices)

    ref_scout = "scout_v3" if (art_root / "scout_v3" / "fold0_gains.npy").exists() else "exp_008a"
    gpu_ok = has_cuda_gpu()
    results: dict[str, dict[str, Any]] = {}

    for exp_id in models_to_run:
        m_t0 = time.time()
        artifacts_dir = art_root / exp_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        oof_probs = np.zeros((len(y_all), 5), dtype=np.float32)
        test_probs = np.zeros((len(x_test), 5), dtype=np.float32)
        pl_counts: list[int] = []

        print(f"\n{'=' * 80}\n[{exp_id}] Fold-Isolated Pseudo-Labeling 시작 (Teachers={teacher_ids})\n{'=' * 80}")

        for fold_idx in range(5):
            f_t0 = time.time()
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]
            y_tr = y_all[tr_idx]
            y_va = y_all[va_idx]

            t_probs = _load_fold_teacher_probs(art_root, teacher_ids, fold_idx)
            pl_mask, pl_labels = select_fold_isolated_pseudo_labels(t_probs, conf_threshold=conf_threshold)
            pl_idx = np.where(pl_mask)[0]
            pl_counts.append(len(pl_idx))

            top_k = 1000 if exp_id != "exp_023b" else 1100
            sel_idx_raw = _select_fold_feature_indices(art_root, ref_scout, fold_idx, n_base_feats, top_k)
            sel_idx = (
                np.array([i for i in sel_idx_raw if i not in native_cat_set], dtype=np.int64)
                if exp_id == "exp_023b"
                else sel_idx_raw
            )

            tr_te, va_te, te_te = fit_fold_smoothed_target_encoding(
                x_all[tr_idx][:, te_col_indices], y_tr, x_all[va_idx][:, te_col_indices], x_test[:, te_col_indices], seed=seed + fold_idx * 37
            )
            t_tr, t_va, t_te, _ = compute_fold_tail_axis_features(x_all[tr_idx], x_all[va_idx], x_test, feat_names)
            pm_tr, pm_va, pm_te, _ = compute_fold_peer_and_manifold_features(x_all[tr_idx], y_tr, x_all[va_idx], x_test, feat_names)

            x_tr_num = np.hstack([x_all[tr_idx][:, sel_idx], tr_te, t_tr, pm_tr]).astype(np.float32)
            x_va_num = np.hstack([x_all[va_idx][:, sel_idx], va_te, t_va, pm_va]).astype(np.float32)
            x_te_num = np.hstack([x_test[:, sel_idx], te_te, t_te, pm_te]).astype(np.float32)
            del tr_te, va_te, te_te, t_tr, t_va, t_te, pm_tr, pm_va, pm_te

            x_aug_num = np.vstack([x_tr_num, x_te_num[pl_idx]]).astype(np.float32)
            y_aug = np.concatenate([y_tr, pl_labels]).astype(np.int32)
            w_aug = np.concatenate([np.ones(len(y_tr), dtype=np.float32), np.full(len(pl_idx), pl_weight, dtype=np.float32)])
            del x_tr_num
            gc.collect()

            if exp_id == "exp_023a":
                # XGBoost GPU + Fold-Isolated PL
                device_str = "cuda" if gpu_ok else "cpu"
                if gpu_ok:
                    dtrain = xgb.QuantileDMatrix(x_aug_num, label=y_aug, weight=w_aug, max_bin=256)
                    dval = xgb.QuantileDMatrix(x_va_num, label=y_va, ref=dtrain, max_bin=256)
                else:
                    dtrain = xgb.DMatrix(x_aug_num, label=y_aug, weight=w_aug)
                    dval = xgb.DMatrix(x_va_num, label=y_va)
                params = {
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
                    "seed": seed + fold_idx * 41,
                    "verbosity": 0,
                }
                bst = xgb.train(params, dtrain, num_boost_round=4500, evals=[(dval, "val")], early_stopping_rounds=140, verbose_eval=500)
                best_it = int(bst.best_iteration) + 1
                vp = bst.predict(dval, iteration_range=(0, best_it)).astype(np.float32)
                dtest = xgb.DMatrix(x_te_num)
                tp = bst.predict(dtest, iteration_range=(0, best_it)).astype(np.float32)
                (artifacts_dir / f"xgb_fold{fold_idx}.ubj").write_bytes(bytes(bst[:best_it].save_raw(raw_format="ubj")))
                del dtrain, dval, dtest, bst
                cleanup_gpu()

            elif exp_id == "exp_023b":
                # CatBoost GPU Symmetric + NativeCat + Fold-Isolated PL
                x_tr_cat = np.nan_to_num(x_all[tr_idx][:, native_cat_indices], nan=-1.0).astype(np.int32)
                x_pl_cat = np.nan_to_num(x_test[pl_idx][:, native_cat_indices], nan=-1.0).astype(np.int32)
                x_aug_cat = np.vstack([x_tr_cat, x_pl_cat])
                x_va_cat = np.nan_to_num(x_all[va_idx][:, native_cat_indices], nan=-1.0).astype(np.int32)
                x_te_cat = np.nan_to_num(x_test[:, native_cat_indices], nan=-1.0).astype(np.int32)

                n_num = x_aug_num.shape[1]
                cat_idx_list = list(range(n_num, n_num + x_aug_cat.shape[1]))

                def _mk_pool(xn: np.ndarray, xc: np.ndarray, yv: np.ndarray | None, wv: np.ndarray | None) -> Pool:
                    dd = {f"f{i}": xn[:, i] for i in range(n_num)}
                    for j in range(xc.shape[1]):
                        dd[f"c{j}"] = xc[:, j]
                    return Pool(pd.DataFrame(dd), label=yv, weight=wv, cat_features=cat_idx_list)

                tr_pool = _mk_pool(x_aug_num, x_aug_cat, y_aug, w_aug)
                va_pool = _mk_pool(x_va_num, x_va_cat, y_va, None)
                te_pool = _mk_pool(x_te_num, x_te_cat, None, None)

                cb = CatBoostClassifier(
                    loss_function="MultiClass",
                    eval_metric="MultiClass",
                    task_type="GPU" if gpu_ok else "CPU",
                    gpu_ram_part=0.75 if gpu_ok else None,
                    iterations=8500 if gpu_ok else 1500,
                    learning_rate=0.03 if gpu_ok else 0.06,
                    depth=6,
                    l2_leaf_reg=6.0,
                    border_count=128,
                    random_seed=seed + fold_idx * 47,
                    early_stopping_rounds=200,
                    verbose=600,
                    allow_writing_files=False,
                )
                cb.fit(tr_pool, eval_set=va_pool, use_best_model=True)
                vp = cb.predict_proba(va_pool).astype(np.float32)
                tp = cb.predict_proba(te_pool).astype(np.float32)
                cb.save_model(os.path.relpath(artifacts_dir / f"catboost_fold{fold_idx}.cbm", Path.cwd()))
                del tr_pool, va_pool, te_pool, cb, x_aug_cat, x_tr_cat, x_pl_cat, x_va_cat, x_te_cat
                cleanup_gpu()

            else:
                # exp_023c: LightGBM v3 + Fold-Isolated PL
                lgb_params = {
                    "objective": "multiclass",
                    "num_class": 5,
                    "metric": "multi_logloss",
                    "boosting_type": "gbdt",
                    "force_col_wise": True,
                    "max_bin": 255,
                    "learning_rate": 0.025,
                    "num_leaves": 63,
                    "max_depth": 8,
                    "min_child_samples": 12,
                    "max_delta_step": 2.0,
                    "subsample": 0.80,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.25,
                    "reg_alpha": 1.5,
                    "reg_lambda": 6.0,
                    "n_jobs": get_recommended_cpu_threads(max_threads=18),
                    "random_state": seed + fold_idx * 53,
                    "verbose": -1,
                }
                dtrain = lgb.Dataset(x_aug_num, label=y_aug, weight=w_aug, params=lgb_params, free_raw_data=True)
                dval = lgb.Dataset(x_va_num, label=y_va, reference=dtrain, params=lgb_params, free_raw_data=True)
                bst = lgb.train(
                    lgb_params,
                    dtrain,
                    num_boost_round=4200,
                    valid_sets=[dval],
                    callbacks=[lgb.early_stopping(stopping_rounds=140, verbose=False), lgb.log_evaluation(period=400)],
                )
                best_it = int(bst.best_iteration)
                vp = bst.predict(x_va_num, num_iteration=best_it).astype(np.float32)
                tp = bst.predict(x_te_num, num_iteration=best_it).astype(np.float32)
                (artifacts_dir / f"lgbm_fold{fold_idx}.txt").write_text(bst.model_to_string(num_iteration=best_it), encoding="utf-8")
                del dtrain, dval, bst

            oof_probs[va_idx] = vp
            test_probs += tp / 5.0
            np.save(artifacts_dir / f"fold{fold_idx}_test.npy", tp)
            del x_aug_num, x_va_num, x_te_num
            gc.collect()
            print(f"  [Fold {fold_idx}] PL={len(pl_idx):,} | Raw F1={evaluate_predictions(y_va, np.argmax(vp, axis=1))['macro_f1']:.5f} | {time.time()-f_t0:.1f}s")

        np.save(oof_dir / f"{exp_id}_oof.npy", oof_probs)
        np.save(oof_dir / f"{exp_id}_test.npy", test_probs)
        raw_m = evaluate_predictions(y_all, np.argmax(oof_probs, axis=1))
        prob_m = evaluate_probabilities(y_all, oof_probs)
        nest_m = nested_oof_postprocess(oof_probs, y_all, folds, n_rounds=3)

        summary = {
            "exp_id": exp_id,
            "teachers": teacher_ids,
            "conf_threshold": conf_threshold,
            "mean_pl_samples": int(np.mean(pl_counts)),
            "oof_logloss": prob_m["oof_logloss"],
            "ap_A": prob_m["class_pr_auc"]["A"],
            "ap_B": prob_m["class_pr_auc"]["B"],
            "raw_macro_f1": raw_m["macro_f1"],
            "nested_macro_f1": nest_m["nested_metrics"]["macro_f1"],
            "nested_class_f1": nest_m["nested_metrics"]["class_f1"],
            "elapsed_sec": round(time.time() - m_t0, 1),
        }
        with (artifacts_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        results[exp_id] = summary
        print(f"[{exp_id}] Prob: {format_prob_summary(prob_m)} | Nested: {format_metrics_summary(nest_m['nested_metrics'])}")

    del x_all, x_test
    gc.collect()
    return results


if __name__ == "__main__":
    run_pl_models()
