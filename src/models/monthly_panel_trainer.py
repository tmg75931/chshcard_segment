"""Phase 3A: 240만 행 월별 패널 직접 학습 GPU 모델 (접근법 B — Zero Group Leakage).

핵심 구조:
- Train 400,000명 × 6개월 = 2,400,000행 (Test 100,000명 × 6개월 = 600,000행)을 월별 행 단위로 직접 학습
- 반드시 `folds.parquet`의 고객 ID 단위 Fold를 6개월 행 전체에 동일 매핑하여 동일 고객이 Train/Val에 절대 동시 출현하지 않도록 보장
- RTX 4060 GPU `QuantileDMatrix` (`device="cuda"`)로 240만 행 × ~160 피처를 고속 학습 후,
  고객별 6개월 확률 텐서 `(N, 6, 5)`로부터:
  1) 최근월 가중 로그-평균 고객 확률 `(N, 5)` -> `experiments/oof/{exp_id}_{oof,test}.npy`
  2) 6개월 확률 궤적 메타 피처 `(N, 25)` (mean, std, max, min, last-first) -> `experiments/artifacts/{exp_id}/monthly_meta_{oof,test}.npy`
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaners import NEGATIVE_SENTINELS, POSITIVE_DATE_SENTINELS
from src.evaluation.metrics import (
    evaluate_predictions,
    evaluate_probabilities,
    format_metrics_summary,
    format_prob_summary,
)
from src.evaluation.postprocess import nested_oof_postprocess
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, get_recommended_cpu_threads, has_cuda_gpu

# 240만 행 월별 패널 학습용 핵심 도메인 원천 컬럼 (메모리 안전: ~135 원천 + ~25 월별비율 + ~15 직전월증감)
PANEL_RAW_COLS: dict[str, list[str]] = {
    "1.회원정보": [
        "입회경과개월수_신용",
        "유효카드수_신용체크",
        "유효카드수_신용",
        "유효카드수_체크",
        "이용카드수_신용체크",
        "이용카드수_신용",
        "이용금액_R3M_신용체크",
        "이용금액_R3M_신용",
        "이용금액_R3M_체크",
        "_1순위카드이용금액",
        "_1순위카드이용건수",
        "_2순위카드이용금액",
        "_2순위카드이용건수",
    ],
    "2.신용정보": [
        "최초한도금액",
        "카드이용한도금액",
        "CA한도금액",
        "일시상환론한도금액",
        "월상환론한도금액",
        "상향가능한도금액",
        "상향가능CA한도금액",
        "CA이자율_할인전",
        "CL이자율_할인전",
        "RV일시불이자율_할인전",
    ],
    "3.승인매출정보": [
        "이용건수_신용_B0M",
        "이용건수_일시불_B0M",
        "이용건수_할부_B0M",
        "이용건수_CA_B0M",
        "이용건수_체크_B0M",
        "이용금액_일시불_B0M",
        "이용금액_할부_B0M",
        "이용금액_할부_유이자_B0M",
        "이용금액_할부_무이자_B0M",
        "이용금액_CA_B0M",
        "이용금액_체크_B0M",
        "이용금액_카드론_B0M",
        "이용금액_일시불_R12M",
        "이용금액_할부_R12M",
        "이용금액_CA_R12M",
        "이용금액_체크_R12M",
        "최대이용금액_일시불_R12M",
        "최대이용금액_할부_R12M",
        "최대이용금액_CA_R12M",
        "이용금액_일시불_R6M",
        "이용금액_할부_R6M",
        "이용금액_일시불_R3M",
        "이용금액_할부_R3M",
        "이용가맹점수",
        "이용금액_해외",
        "쇼핑_백화점_이용금액",
        "쇼핑_마트_이용금액",
        "쇼핑_온라인_이용금액",
        "_1순위업종_이용금액",
        "_2순위업종_이용금액",
        "이용금액_온라인_B0M",
        "이용금액_오프라인_B0M",
        "이용금액_온라인_R6M",
        "이용금액_오프라인_R6M",
        "이용금액_간편결제_B0M",
        "정상청구원금_B0M",
        "선입금원금_B0M",
        "정상입금원금_B0M",
        "연체입금원금_B0M",
        "정상청구원금_B2M",
        "정상입금원금_B2M",
        "연체입금원금_B2M",
        "정상청구원금_B5M",
        "선입금원금_B5M",
        "정상입금원금_B5M",
        "연체입금원금_B5M",
        "연속유실적개월수_기본_24M_카드",
        "연속무실적개월수_기본_24M_카드",
    ],
    "4.청구입금정보": [
        "청구금액_B0",
        "청구금액_R3M",
        "청구금액_R6M",
        "포인트_적립포인트_R12M",
        "포인트_적립포인트_R3M",
        "포인트_잔여포인트_B0M",
        "마일_적립포인트_R12M",
        "할인금액_R3M",
        "할인금액_B0M",
        "혜택수혜금액_R3M",
        "혜택수혜금액",
    ],
    "5.잔액정보": [
        "잔액_일시불_B0M",
        "잔액_할부_B0M",
        "잔액_현금서비스_B0M",
        "잔액_리볼빙일시불이월_B0M",
        "잔액_리볼빙CA이월_B0M",
        "잔액_카드론_B0M",
        "월중평잔_일시불_B0M",
        "월중평잔_할부_B0M",
        "월중평잔_CA_B0M",
        "연체잔액_B0M",
        "RV_평균잔액_R12M",
        "RV_최대잔액_R12M",
        "월중평잔",
        "월중평잔_일시불",
        "월중평잔_할부",
        "월중평잔_CA",
        "월중평잔_카드론",
        "평잔_3M",
        "평잔_6M",
    ],
    "8.성과정보": [
        "잔액_신판평균한도소진율_r6m",
        "잔액_신판최대한도소진율_r6m",
        "잔액_신판평균한도소진율_r3m",
        "잔액_신판ca평균한도소진율_r6m",
        "잔액_신판ca최대한도소진율_r6m",
        "증감율_이용금액_신용_분기",
        "증감율_이용금액_일시불_분기",
        "혜택수혜율_R3M",
        "혜택수혜율_B0M",
    ],
}

DELTA_COLS: list[str] = [
    "카드이용한도금액",
    "이용금액_일시불_B0M",
    "이용금액_할부_B0M",
    "이용금액_CA_B0M",
    "정상청구원금_B0M",
    "청구금액_B0",
    "잔액_일시불_B0M",
    "잔액_할부_B0M",
    "잔액_현금서비스_B0M",
    "월중평잔",
    "평잔_6M",
    "잔액_신판평균한도소진율_r6m",
]


def map_customer_folds_to_panel(customer_folds: np.ndarray, n_months: int = 6) -> np.ndarray:
    """고객 단위 Fold(N,)를 월별 스택 순서(month 0..5 순차 concat)의 패널 행(6*N,)에 정확히 매핑.

    동일 고객의 6개월 관측치가 100% 동일한 Fold에 배정되어 Group Leakage를 원천 차단합니다.
    """
    return np.tile(np.asarray(customer_folds, dtype=np.int32), n_months)


def aggregate_monthly_probs_to_customer(
    panel_probs: np.ndarray,
    n_customers: int,
    n_months: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """패널 예측 확률 (6*N, 5)를 고객 단위 (N, 5) 최근월 가중 로그-평균 확률과 (N, 25) 궤적 메타피처로 집계."""
    p6 = np.clip(panel_probs.reshape(n_months, n_customers, 5), 1e-7, 1.0)  # (6, N, 5)
    p6 = np.transpose(p6, (1, 0, 2)).astype(np.float64)  # (N, 6, 5)

    # 최근월로 갈수록 점진적 가중치 부여 (201807 -> 201812)
    w = np.array([0.10, 0.12, 0.15, 0.18, 0.21, 0.24], dtype=np.float64).reshape(1, n_months, 1)
    log_p = np.log(p6)
    w_log = np.sum(log_p * w, axis=1)  # (N, 5)
    w_log -= np.max(w_log, axis=1, keepdims=True)
    cust_prob = np.exp(w_log)
    cust_prob /= np.sum(cust_prob, axis=1, keepdims=True)

    # 6개월 확률 궤적 메타 피처 (25개): mean, std, max, min, last - first
    meta = np.concatenate(
        [
            np.mean(p6, axis=1),
            np.std(p6, axis=1),
            np.max(p6, axis=1),
            np.min(p6, axis=1),
            p6[:, -1, :] - p6[:, 0, :],
        ],
        axis=1,
    ).astype(np.float32)
    return cust_prob.astype(np.float32), meta


def _build_monthly_panel_matrix(
    raw_split_dir: Path,
    months: list[int],
    cache_path: Path,
) -> tuple[np.ndarray, list[str], int]:
    """6개월 × 8도메인 핵심 피처 + 월별 교차 비율 + 1개월 증감(delta_1m) 패널 Float32 행렬 구축/캐싱."""
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])
    n_cust = len(base_ids)

    meta_json = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_json.exists():
        with meta_json.open("r", encoding="utf-8") as f:
            info = json.load(f)
        feat_names = info["feature_names"]
        expected_bytes = n_cust * len(months) * len(feat_names) * 4
        if cache_path.stat().st_size == expected_bytes:
            mm = np.memmap(cache_path, dtype=np.float32, mode="r", shape=(n_cust * len(months), len(feat_names)))
            return mm, feat_names, n_cust

    suffix_map = {
        "1.회원정보": "회원정보",
        "2.신용정보": "신용정보",
        "3.승인매출정보": "승인매출정보",
        "4.청구입금정보": "청구정보",
        "5.잔액정보": "잔액정보",
        "8.성과정보": "성과정보",
    }
    sentinels_f64 = [float(x) for x in (NEGATIVE_SENTINELS + POSITIVE_DATE_SENTINELS + [-99])]

    # 스키마에 실제 존재하는 컬럼 확정
    avail_by_dom: dict[str, list[str]] = {}
    for dom, cols in PANEL_RAW_COLS.items():
        p0 = raw_split_dir / dom / f"{months[0]}_{split_name}_{suffix_map[dom]}.parquet"
        sch = set(pq.read_schema(p0).names)
        avail_by_dom[dom] = [c for c in cols if c in sch]

    month_arrays: list[np.ndarray] = []
    feat_names: list[str] = []
    prev_delta_mat: np.ndarray | None = None

    for m_idx, m in enumerate(months):
        parts: list[pl.DataFrame] = []
        for dom, cols in avail_by_dom.items():
            if not cols:
                continue
            fpath = raw_split_dir / dom / f"{m}_{split_name}_{suffix_map[dom]}.parquet"
            read_cols = ["ID"] + cols if dom == "1.회원정보" else cols
            df_m = pl.read_parquet(fpath, columns=read_cols)
            if dom == "1.회원정보":
                assert df_m["ID"].equals(base_ids["ID"]), f"{fpath} ID 정렬 불일치!"
                df_m = df_m.drop("ID")
            exprs = [
                pl.when(pl.col(c).cast(pl.Float64).is_in(sentinels_f64))
                .then(None)
                .otherwise(pl.col(c))
                .cast(pl.Float32)
                .alias(c)
                for c in cols
            ]
            parts.append(df_m.with_columns(exprs))

        d = pl.concat(parts, how="horizontal")
        del parts

        def _c(name: str) -> pl.Expr:
            return pl.col(name).clip(0.0).fill_null(0.0) if name in d.columns else pl.lit(0.0, dtype=pl.Float32)

        lump = _c("이용금액_일시불_B0M")
        inst = _c("이용금액_할부_B0M")
        ca_amt = _c("이용금액_CA_B0M")
        cl_amt = _c("이용금액_카드론_B0M")
        tot_spend = lump + inst + ca_amt + cl_amt
        bal_lump = _c("잔액_일시불_B0M")
        int_bal = (
            _c("잔액_할부_B0M")
            + _c("잔액_현금서비스_B0M")
            + _c("잔액_리볼빙일시불이월_B0M")
            + _c("잔액_리볼빙CA이월_B0M")
            + _c("잔액_카드론_B0M")
        )
        tot_bal = bal_lump + int_bal
        lim = _c("카드이용한도금액")
        bill_b0 = _c("청구금액_B0")
        ann_orig = _c("정상청구원금_B0M") + _c("정상청구원금_B2M") + _c("정상청구원금_B5M")
        r12_tot = _c("이용금액_일시불_R12M") + _c("이용금액_할부_R12M") + _c("이용금액_체크_R12M")

        d = d.with_columns(
            [
                pl.lit(float(m_idx), dtype=pl.Float32).alias("panel_month_idx"),
                tot_spend.cast(pl.Float32).alias("panel_총신용승인액"),
                int_bal.cast(pl.Float32).alias("panel_이자성여신잔액"),
                ann_orig.cast(pl.Float32).alias("panel_연간복원정상청구원금"),
                r12_tot.cast(pl.Float32).alias("panel_R12M총이용액"),
                (tot_spend / (lim + 10.0)).cast(pl.Float32).alias("panel_한도대비승인율"),
                (tot_bal / (lim + 10.0)).cast(pl.Float32).alias("panel_한도대비잔액율"),
                (int_bal / (bal_lump + 10.0)).cast(pl.Float32).alias("panel_이자성대비일시불비율"),
                (int_bal / (tot_bal + 10.0)).cast(pl.Float32).alias("panel_이자성잔액비중"),
                (inst / (tot_spend + 10.0)).cast(pl.Float32).alias("panel_할부비중"),
                ((ca_amt + cl_amt) / (tot_spend + 10.0)).cast(pl.Float32).alias("panel_현금대출비중"),
                (bill_b0 / (lim + 10.0)).cast(pl.Float32).alias("panel_한도대비청구비율"),
                (ann_orig / (lim + 10.0)).cast(pl.Float32).alias("panel_한도대비연간청구배율"),
            ]
        )

        # 직전월 대비 1개월 증감 (delta_1m)
        avail_delta = [c for c in DELTA_COLS if c in d.columns]
        curr_delta = np.nan_to_num(d.select(avail_delta).to_numpy().astype(np.float32, copy=False), nan=0.0)
        if prev_delta_mat is None:
            diff_mat = np.zeros_like(curr_delta, dtype=np.float32)
        else:
            diff_mat = (curr_delta - prev_delta_mat).astype(np.float32)
        prev_delta_mat = curr_delta

        base_mat = d.to_numpy().astype(np.float32, copy=False)
        full_m = np.hstack([base_mat, diff_mat]).astype(np.float32, copy=False)
        if not feat_names:
            feat_names = list(d.columns) + [f"{c}__delta1m" for c in avail_delta]
        month_arrays.append(full_m)
        del d, base_mat, diff_mat
        gc.collect()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mm_w = np.memmap(cache_path, dtype=np.float32, mode="w+", shape=(n_cust * len(months), len(feat_names)))
    for m_idx, arr in enumerate(month_arrays):
        mm_w[m_idx * n_cust : (m_idx + 1) * n_cust] = arr
    mm_w.flush()
    del mm_w, month_arrays
    gc.collect()

    with meta_json.open("w", encoding="utf-8") as f:
        json.dump({"feature_names": feat_names, "n_customers": n_cust}, f, ensure_ascii=False, indent=2)

    mm_r = np.memmap(cache_path, dtype=np.float32, mode="r", shape=(n_cust * len(months), len(feat_names)))
    return mm_r, feat_names, n_cust


def train_monthly_panel_xgb_cv(
    exp_id: str = "exp_011",
    xgb_params: dict[str, Any] | None = None,
    num_boost_round: int = 2400,
    early_stopping_rounds: int = 100,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """240만 행 월별 패널 XGBoost GPU 5-Fold 학습 (고객 ID 그룹 격리 + 6M 확률 궤적 집계)."""
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    months = cfg["project"]["months"]
    n_months = len(months)
    set_seed(seed)

    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / exp_id
    oof_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(processed_dir / "folds.parquet")
    y_cust = folds_df["target"].to_numpy(dtype=np.int32)
    folds_cust = folds_df["fold"].to_numpy(dtype=np.int32)

    print(f"[{exp_id}] 240만/60만 행 월별 패널 행렬 로드/구축 중...")
    x_tr_panel, feat_names, n_tr_cust = _build_monthly_panel_matrix(
        raw_dir / "train", months, interim_dir / "monthly_panel_train.dat"
    )
    x_te_panel, feat_names_te, n_te_cust = _build_monthly_panel_matrix(
        raw_dir / "test", months, interim_dir / "monthly_panel_test.dat"
    )
    assert feat_names == feat_names_te and n_tr_cust == len(y_cust)
    print(f"  -> 패널 준비 완료: Train {x_tr_panel.shape}, Test {x_te_panel.shape} | RAM {get_process_memory_mb():.0f} MB")

    y_panel = np.tile(y_cust, n_months)
    folds_panel = map_customer_folds_to_panel(folds_cust, n_months=n_months)

    gpu_ok = use_gpu and has_cuda_gpu()
    device_str = "cuda" if gpu_ok else "cpu"

    default_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": 5,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": device_str,
        "max_bin": 256,
        "learning_rate": 0.035,
        "max_depth": 7,
        "min_child_weight": 0.2,
        "max_delta_step": 2.5,
        "subsample": 0.75,
        "colsample_bytree": 0.45,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "nthread": get_recommended_cpu_threads(max_threads=18),
        "seed": seed,
        "verbosity": 0,
    }
    if xgb_params:
        default_params.update(xgb_params)

    panel_oof = np.zeros((len(y_panel), 5), dtype=np.float32)
    panel_test = np.zeros((len(x_te_panel), 5), dtype=np.float32)
    best_iters: list[int] = []
    max_bin_val = int(default_params.get("max_bin", 256))

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_mask = folds_panel != fold_idx
        va_mask = folds_panel == fold_idx
        model_path = artifacts_dir / f"panel_xgb_fold{fold_idx}.ubj"

        if model_path.exists() and model_path.stat().st_size > 10_000:
            bst = xgb.Booster()
            bst.load_model(bytearray(model_path.read_bytes()))
            bst.set_param({"device": device_str})
            dval = xgb.DMatrix(x_tr_panel[va_mask])
            dtest = xgb.DMatrix(x_te_panel)
            panel_oof[va_mask] = bst.predict(dval).astype(np.float32)
            panel_test += bst.predict(dtest).astype(np.float32) / 5.0
            best_iters.append(int(bst.num_boosted_rounds()))
            del dval, dtest, bst
            status_tag = "RESUMED"
        else:
            dtrain = xgb.QuantileDMatrix(x_tr_panel[tr_mask], label=y_panel[tr_mask], max_bin=max_bin_val)
            dval = xgb.QuantileDMatrix(x_tr_panel[va_mask], label=y_panel[va_mask], ref=dtrain, max_bin=max_bin_val)
            fold_p = dict(default_params)
            fold_p["seed"] = seed + fold_idx * 37
            bst = xgb.train(
                fold_p,
                dtrain,
                num_boost_round=num_boost_round,
                evals=[(dval, "val")],
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=300,
            )
            best_it = int(bst.best_iteration) + 1
            best_iters.append(best_it)
            panel_oof[va_mask] = bst.predict(dval, iteration_range=(0, best_it)).astype(np.float32)
            dtest = xgb.DMatrix(x_te_panel)
            panel_test += bst.predict(dtest, iteration_range=(0, best_it)).astype(np.float32) / 5.0
            model_path.write_bytes(bytes(bst[:best_it].save_raw(raw_format="ubj")))
            del dtrain, dval, dtest, bst
            status_tag = "TRAINED"

        print(
            f"  [Panel Fold {fold_idx} {status_tag} ({device_str})] iter={best_iters[-1]} | "
            f"{time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        cleanup_gpu()

    cust_oof, meta_oof = aggregate_monthly_probs_to_customer(panel_oof, n_tr_cust, n_months=n_months)
    cust_test, meta_test = aggregate_monthly_probs_to_customer(panel_test, n_te_cust, n_months=n_months)

    del x_tr_panel, x_te_panel, panel_oof, panel_test
    cleanup_gpu()

    oof_path = oof_dir / f"{exp_id}_oof.npy"
    test_path = oof_dir / f"{exp_id}_test.npy"
    np.save(oof_path, cust_oof)
    np.save(test_path, cust_test)
    np.save(artifacts_dir / "monthly_meta_oof.npy", meta_oof)
    np.save(artifacts_dir / "monthly_meta_test.npy", meta_test)

    post_res = nested_oof_postprocess(cust_oof, y_cust, folds_cust, n_rounds=4, reg_strength=2e-5)
    prob_res = evaluate_probabilities(y_cust, cust_oof)
    print("\n" + "=" * 92)
    print(format_prob_summary(prob_res, prefix=f"{exp_id} MONTHLY-PANEL PROB OOF"))
    print(format_metrics_summary(post_res["raw_metrics"], prefix=f"{exp_id} RAW OOF"))
    print(format_metrics_summary(post_res["nested_metrics"], prefix=f"{exp_id} NESTED-POST OOF"))
    print("=" * 92)

    summary = {
        "exp_id": exp_id,
        "model_family": f"Monthly-Panel 2.4M XGBoost ({device_str})",
        "n_panel_features": len(feat_names),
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


if __name__ == "__main__":
    train_monthly_panel_xgb_cv()
