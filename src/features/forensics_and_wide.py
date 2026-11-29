"""Phase 3 포렌식 기반 초고밀도 피처 엔지니어링 파이프라인 (fg_005_forensics_wide_group).

exp_018 OOF 오분류 정밀 포렌식에서 발굴한 4대 돌파구를 구현한다:
1. 11개월 복원 청구·입금 시계열 (`ts11_*`):
   - `3.승인매출정보`의 `B5M`, `B2M`, `B0M`을 6개 기준년월(201807~201812)에 시점 정합(stitching)하여
     201802~201812 정확한 11개월 연속 시계열 및 복원 편차(revision delta)를 산출한다.
2. True B / True A 전용 포렌식 판별 피처 (`vipb_*`, `vipa_*`):
   - True B: 단일 카드 극단 집중도(`_2순위카드` 미사용), 초저변동 고바닥 청구(`floor6`/`cv6`),
     상대적 저한도 + 한도소진율 상승 조합
   - True A: 3개월 무이자 할부 구조(`할부금액/건수_무이자_3M_R12M`), 청구 안정성 및 한도 여력
3. Top 핵심 Gain·포렌식 원천 변수 Wide 6개월 피벗 & 월간 2차 가속도 (`w6_*`):
   - m07, m09, m11, m12 직접 관측치 + d_12_11, d_12_10, d_10_07, accel((m12-m10)-(m10-m07))
4. Fold 내부 무누수 Peer-Group 상대 Z-Score/Ratio & VIP Manifold k-NN/중심 거리 유틸:
   - `compute_fold_peer_and_manifold_features(x_tr, y_tr, x_va, x_te, feat_names)`
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaners import clean_domain_lazy_or_df
from src.utils.config import get_process_memory_mb, load_config, resolve_path

# 11개월(201802~201812) 복원 대상 시차 컬럼 베이스명
TS11_BASE_COLS: list[str] = [
    "정상청구원금",
    "정상입금원금",
    "선입금원금",
    "연체입금원금",
]

# Wide 6개월 피벗(m07, m09, m11, m12 + 월간 모멘텀/가속도) 대상 핵심 동적 컬럼
WIDE_DOMAIN_COLS: dict[str, list[str]] = {
    "1.회원정보": [
        "이용금액_R3M_신용체크",
        "이용금액_R3M_신용",
        "_1순위카드이용금액",
        "_1순위카드이용건수",
        "_2순위카드이용금액",
        "_2순위카드이용건수",
        "이용카드수_신용",
        "유효카드수_신용",
        "이용가능여부_해외겸용_본인",
        "연령",
        "이용금액대",
    ],
    "2.신용정보": [
        "카드이용한도금액",
        "카드이용한도금액_B1M",
        "카드이용한도금액_B2M",
        "CA한도금액",
        "상향가능한도금액",
        "CA이자율_할인전",
        "CL이자율_할인전",
        "월상환론한도금액",
    ],
    "3.승인매출정보": [
        "이용금액_일시불_B0M",
        "이용금액_할부_B0M",
        "이용금액_할부_유이자_B0M",
        "이용금액_할부_무이자_B0M",
        "이용금액_CA_B0M",
        "이용금액_카드론_B0M",
        "이용금액_체크_B0M",
        "이용금액_일시불_R12M",
        "이용금액_할부_R12M",
        "이용금액_체크_R12M",
        "이용건수_신용_R12M",
        "최대이용금액_CA_R12M",
        "이용금액_오프라인_B0M",
        "이용금액_오프라인_R3M",
        "이용금액_온라인_B0M",
        "할부금액_무이자_3M_R12M",
        "할부건수_무이자_3M_R12M",
        "할부금액_3M_R12M",
        "할부금액_유이자_3M_R12M",
        "연속유실적개월수_기본_24M_카드",
    ],
    "4.청구입금정보": [
        "청구금액_B0",
        "청구금액_R3M",
        "청구금액_R6M",
        "포인트_적립포인트_R12M",
        "마일_적립포인트_R12M",
        "혜택수혜금액_R3M",
    ],
    "5.잔액정보": [
        "잔액_일시불_B0M",
        "잔액_할부_B0M",
        "잔액_현금서비스_B0M",
        "잔액_리볼빙일시불이월_B0M",
        "잔액_카드론_B0M",
        "월중평잔",
        "평잔_3M",
        "평잔_6M",
    ],
    "8.성과정보": [
        "잔액_신판평균한도소진율_r3m",
        "잔액_신판평균한도소진율_r6m",
        "잔액_신판최대한도소진율_r6m",
        "잔액_신판ca최대한도소진율_r6m",
        "혜택수혜율_R3M",
    ],
}

# Fold 내부 Peer-Group(한도/이용금액대, 연령/LifeStage) 상대 Z-Score 대상 핵심 지표
PEER_TARGET_COLS: list[str] = [
    "정상청구원금_B0M__mean6",
    "정상청구원금_B5M__mean6",
    "청구금액_R6M__mean6",
    "평잔_6M__mean6",
    "이용금액_R3M_신용체크__mean6",
    "_1순위카드이용금액__mean6",
    "_2순위카드이용금액__max6",
    "rat_이자성여신잔액합계__mean6",
    "rat_한도대비총잔액비율__mean6",
    "잔액_신판평균한도소진율_r6m__last",
    "잔액_신판ca최대한도소진율_r6m__last",
    "CA한도금액__mean6",
    "할부금액_무이자_3M_R12M__mean6",
    "traj_정상청구원금_B0M__floor6",
    "traj_정상청구원금_B0M__cv6",
    "vip_고액청구x이자성잔액교차점수__min6",
]

# Fold 내부 VIP Manifold (A/B/C 중심 & k-NN 거리) 산출용 포렌식 핵심 축
MANIFOLD_CANDIDATE_COLS: list[str] = [
    "_2순위카드이용건수__min6",
    "_2순위카드이용건수__max6",
    "_2순위카드이용금액__min6",
    "_2순위카드이용금액__max6",
    "vipb_단일카드금액집중도",
    "vipb_단일카드건수집중도",
    "vipb_저변동고바닥점수",
    "vipb_CA한도대비청구배율",
    "traj_정상청구원금_B0M__floor6",
    "traj_정상청구원금_B0M__cv6",
    "잔액_신판평균한도소진율_r3m__diff6",
    "CA한도금액__mean6",
    "카드이용한도금액__mean6",
    "청구금액_R6M__mean6",
    "청구금액_R6M__min6",
    "할부금액_무이자_3M_R12M__mean6",
    "할부건수_무이자_3M_R12M__mean6",
    "vipa_무이자3M비중_전체할부",
    "잔액_신판ca최대한도소진율_r6m__last",
    "vip_고액청구x이자성잔액교차점수__min6",
    "rat_이자성여신잔액합계__mean6",
    "rat_연간R12M신판체크총이용액__mean6",
    "정상청구원금_B5M__mean6",
    "ts11_정상청구원금__mean11",
    "ts11_정상청구원금__floor11",
    "ts11_정상청구원금__cv11",
    "ts11_정상청구원금__slope11",
    "ts11_정상입금_대비_정상청구_11M비율",
]


def _safe_available_cols(parquet_path: Path, candidates: list[str]) -> list[str]:
    schema_set = set(pq.ParquetFile(parquet_path).schema_arrow.names)
    return [c for c in candidates if c in schema_set]


def _clean_float_matrix(arr: np.ndarray) -> np.ndarray:
    """Sentinel(-999999 등) 및 무한대 값을 NaN/0으로 안전 정제."""
    out = arr.astype(np.float32, copy=True)
    out[(out <= -900_000.0) | (out >= 90_000_000.0)] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def reconstruct_11m_series_from_arrays(
    b5m: np.ndarray,
    b2m: np.ndarray,
    b0m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 6) 형태의 B5M, B2M, B0M 관측치(201807~201812)를 받아
    정확한 11개월(201802~201812) 시계열 (N, 11)과 시점 개정 편차(N,)를 복원한다.

    인덱스 매핑 (기준년월 m_idx=0..5 -> 201807..201812):
      201802(0)  <- b5m[:, 0] (201807_B5M)
      201803(1)  <- b5m[:, 1]
      201804(2)  <- b5m[:, 2]
      201805(3)  <- b5m[:, 3] (우선) / b2m[:, 0]
      201806(4)  <- b5m[:, 4] (우선) / b2m[:, 1]
      201807(5)  <- b0m[:, 0] (최신 우선: B0M > B2M > B5M)
      201808(6)  <- b0m[:, 1]
      201809(7)  <- b0m[:, 2]
      201810(8)  <- b0m[:, 3]
      201811(9)  <- b0m[:, 4]
      201812(10) <- b0m[:, 5]
    """
    n = b0m.shape[0]
    series = np.full((n, 11), np.nan, dtype=np.float32)

    # B5M으로 초기 6개월(201802~201807) 채우기
    for i in range(6):
        series[:, i] = b5m[:, i]
    # B2M으로 201805~201810 덮어쓰기 (유효한 값 우선)
    for i in range(6):
        t_idx = 3 + i  # 201807_B2M -> 201805(3) .. 201812_B2M -> 201810(8)
        valid = np.isfinite(b2m[:, i])
        series[valid, t_idx] = b2m[valid, i]
    # B0M으로 201807~201812 덮어쓰기 (가장 최신 관측치 우선)
    for i in range(6):
        t_idx = 5 + i
        valid = np.isfinite(b0m[:, i])
        series[valid, t_idx] = b0m[valid, i]

    # 201807 시점의 B0M 관측치 vs 5개월 뒤(201812) 회고 B5M 관측치 간 차이 (조정/정산 시그널)
    rev_delta = np.nan_to_num(b5m[:, 5], nan=0.0) - np.nan_to_num(b0m[:, 0], nan=0.0)
    return series, rev_delta.astype(np.float32)


def _compute_ts11_stats(series: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """(N, 11) 시계열 배열에서 11개월 통계 및 추세 피처 딕셔너리 생성."""
    s_clean = np.nan_to_num(series, nan=0.0).astype(np.float32)
    mean11 = np.mean(s_clean, axis=1, dtype=np.float32)
    std11 = np.std(s_clean, axis=1, dtype=np.float32)
    min11 = np.min(s_clean, axis=1)
    max11 = np.max(s_clean, axis=1)
    sum11 = np.sum(s_clean, axis=1, dtype=np.float32)
    floor11 = (min11 / (np.maximum(max11, 0.0) + 1.0)).astype(np.float32)
    sustain11 = (mean11 / (np.maximum(max11, 0.0) + 1.0)).astype(np.float32)
    cv11 = (std11 / (np.maximum(mean11, 0.0) + 1.0)).astype(np.float32)
    pos_cnt11 = np.sum(s_clean > 0.0, axis=1).astype(np.float32)

    # 11개월 선형 회귀 기울기 (x = -5..+5, sum(x^2) = 110)
    t_centered = np.arange(-5, 6, dtype=np.float32).reshape(1, 11)
    slope11 = (np.sum(s_clean * t_centered, axis=1) / 110.0).astype(np.float32)

    first3 = np.mean(s_clean[:, :3], axis=1)
    mid5 = np.mean(s_clean[:, 3:8], axis=1)
    last3 = np.mean(s_clean[:, 8:], axis=1)
    last3_over_first3 = ((last3 + 10.0) / (np.maximum(first3, 0.0) + 10.0)).astype(np.float32)
    last3_minus_first3 = (last3 - first3).astype(np.float32)
    h2_over_h1 = ((np.mean(s_clean[:, 6:], axis=1) + 10.0) / (np.maximum(np.mean(s_clean[:, :5], axis=1), 0.0) + 10.0)).astype(np.float32)

    return {
        f"ts11_{prefix}__mean11": mean11,
        f"ts11_{prefix}__std11": std11,
        f"ts11_{prefix}__min11": min11.astype(np.float32),
        f"ts11_{prefix}__max11": max11.astype(np.float32),
        f"ts11_{prefix}__sum11": sum11,
        f"ts11_{prefix}__floor11": floor11,
        f"ts11_{prefix}__sustain11": sustain11,
        f"ts11_{prefix}__cv11": cv11,
        f"ts11_{prefix}__slope11": slope11,
        f"ts11_{prefix}__pos_cnt11": pos_cnt11,
        f"ts11_{prefix}__first3": first3.astype(np.float32),
        f"ts11_{prefix}__mid5": mid5.astype(np.float32),
        f"ts11_{prefix}__last3": last3.astype(np.float32),
        f"ts11_{prefix}__last3_over_first3": last3_over_first3,
        f"ts11_{prefix}__last3_minus_first3": last3_minus_first3,
        f"ts11_{prefix}__h2_over_h1": h2_over_h1,
    }


def _build_ts11_and_wide6_for_split(
    raw_split_dir: Path,
    split: str,
    months: list[int],
    n_rows: int,
    base_ids: pl.DataFrame,
    meta: dict,
) -> pl.DataFrame:
    """원본 월별 Parquet에서 필요한 컬럼만 추출해 11개월 복원 시계열 + Wide 6M 피벗을 생성."""
    cols_dict: dict[str, np.ndarray] = {}

    # 1) 11개월 복원 시계열 (3.승인매출정보 B5M / B2M / B0M)
    apr_files = [raw_split_dir / "3.승인매출정보" / f"{m}_{split}_승인매출정보.parquet" for m in months]
    target_lag_cols: list[str] = []
    for base_c in TS11_BASE_COLS:
        target_lag_cols.extend([f"{base_c}_B5M", f"{base_c}_B2M", f"{base_c}_B0M"])
    avail_lag = _safe_available_cols(apr_files[0], target_lag_cols)

    lag_buffers: dict[str, np.ndarray] = {c: np.zeros((n_rows, 6), dtype=np.float32) for c in avail_lag}
    for m_idx, p in enumerate(apr_files):
        df_m = pl.read_parquet(p, columns=["ID"] + avail_lag)
        assert df_m["ID"].equals(base_ids["ID"]), f"{p} ID 정렬 불일치!"
        for c in avail_lag:
            lag_buffers[c][:, m_idx] = _clean_float_matrix(df_m[c].to_numpy())
        del df_m
    gc.collect()

    ts11_sums: dict[str, np.ndarray] = {}
    for base_c in TS11_BASE_COLS:
        c5, c2, c0 = f"{base_c}_B5M", f"{base_c}_B2M", f"{base_c}_B0M"
        if c5 in lag_buffers and c2 in lag_buffers and c0 in lag_buffers:
            s11, rev_d = reconstruct_11m_series_from_arrays(lag_buffers[c5], lag_buffers[c2], lag_buffers[c0])
            stats = _compute_ts11_stats(s11, base_c)
            cols_dict.update(stats)
            cols_dict[f"ts11_{base_c}__rev_delta"] = rev_d
            ts11_sums[base_c] = stats[f"ts11_{base_c}__sum11"]
    del lag_buffers
    gc.collect()

    # 11개월 4대 원금 교차 비율
    if "정상청구원금" in ts11_sums and "정상입금원금" in ts11_sums:
        bill11 = np.maximum(ts11_sums["정상청구원금"], 0.0)
        cols_dict["ts11_정상입금_대비_정상청구_11M비율"] = (
            np.maximum(ts11_sums["정상입금원금"], 0.0) / (bill11 + 10.0)
        ).astype(np.float32)
    if "정상청구원금" in ts11_sums and "선입금원금" in ts11_sums:
        bill11 = np.maximum(ts11_sums["정상청구원금"], 0.0)
        cols_dict["ts11_선입금_대비_정상청구_11M비율"] = (
            np.maximum(ts11_sums["선입금원금"], 0.0) / (bill11 + 10.0)
        ).astype(np.float32)
    if "정상청구원금" in ts11_sums and "연체입금원금" in ts11_sums:
        bill11 = np.maximum(ts11_sums["정상청구원금"], 0.0)
        cols_dict["ts11_연체_대비_정상청구_11M비율"] = (
            np.maximum(ts11_sums["연체입금원금"], 0.0) / (bill11 + 10.0)
        ).astype(np.float32)

    # 2) Wide 6개월 피벗 & 월간 모멘텀/가속도 (m07, m09, m10, m11, m12)
    target_month_indices = [0, 2, 3, 4, 5]  # 201807, 201809, 201810, 201811, 201812
    const_cols = meta.get("constant_cols", [])
    nom_vocab = meta.get("nominal_vocab", {})

    for domain_folder, cand_cols in WIDE_DOMAIN_COLS.items():
        suffix = "청구정보" if domain_folder == "4.청구입금정보" else domain_folder.split(".", 1)[1]
        sample_p = raw_split_dir / domain_folder / f"{months[0]}_{split}_{suffix}.parquet"
        avail_c = _safe_available_cols(sample_p, cand_cols)
        if not avail_c:
            continue

        # 5개 시점 파일에서 필요한 컬럼만 읽기
        m_arrays: dict[int, np.ndarray] = {}
        valid_num_cols: list[str] = []
        for pos_idx, m_idx in enumerate(target_month_indices):
            m = months[m_idx]
            p = raw_split_dir / domain_folder / f"{m}_{split}_{suffix}.parquet"
            df_m = pl.read_parquet(p, columns=["ID", "기준년월"] + avail_c)
            assert df_m["ID"].equals(base_ids["ID"]), f"{p} ID 정렬 불일치!"
            cleaned, num_cols, _ = clean_domain_lazy_or_df(df_m, const_cols, nom_vocab)
            if pos_idx == 0:
                valid_num_cols = [c for c in avail_c if c in num_cols]
            if valid_num_cols:
                m_arrays[m] = cleaned.select(valid_num_cols).to_numpy().astype(np.float32)
            del df_m, cleaned
        gc.collect()

        if not valid_num_cols:
            continue

        a07 = np.nan_to_num(m_arrays[201807], nan=0.0)
        a09 = np.nan_to_num(m_arrays[201809], nan=0.0)
        a10 = np.nan_to_num(m_arrays[201810], nan=0.0)
        a11 = np.nan_to_num(m_arrays[201811], nan=0.0)
        a12 = np.nan_to_num(m_arrays[201812], nan=0.0)

        for j, cname in enumerate(valid_num_cols):
            cols_dict[f"w6_{cname}__m07"] = a07[:, j]
            cols_dict[f"w6_{cname}__m09"] = a09[:, j]
            cols_dict[f"w6_{cname}__m11"] = a11[:, j]
            # m12는 base __last와 동일하므로 중복 대신 단기/중기/가속도 변화량 중심 생성
            cols_dict[f"w6_{cname}__d_12_11"] = (a12[:, j] - a11[:, j]).astype(np.float32)
            cols_dict[f"w6_{cname}__d_12_10"] = (a12[:, j] - a10[:, j]).astype(np.float32)
            cols_dict[f"w6_{cname}__d_10_07"] = (a10[:, j] - a07[:, j]).astype(np.float32)
            cols_dict[f"w6_{cname}__accel"] = ((a12[:, j] - a10[:, j]) - (a10[:, j] - a07[:, j])).astype(np.float32)

        del m_arrays
        gc.collect()

    out_df = pl.DataFrame(cols_dict)
    return pl.concat([base_ids, out_df], how="horizontal")


def _build_vip_forensics_from_processed(
    proc_dir: Path,
    split: str,
) -> pl.DataFrame:
    """이미 정제된 base + fg003 Parquet에서 True B / True A 전용 포렌식 교차 피처를 초고속 생성."""
    needed_base = [
        "ID",
        "_1순위카드이용금액__last", "_1순위카드이용금액__mean6",
        "_1순위카드이용건수__last", "_1순위카드이용건수__mean6",
        "_2순위카드이용금액__last", "_2순위카드이용금액__mean6", "_2순위카드이용금액__diff6",
        "_2순위카드이용건수__last", "_2순위카드이용건수__mean6", "_2순위카드이용건수__diff6",
        "이용카드수_신용__last", "이용카드수_신용__mean6",
        "유효카드수_신용__last", "유효카드수_신용__mean6",
        "보유신용카드활성률__last",
        "정상청구원금_B0M__last", "정상청구원금_B0M__mean6",
        "카드이용한도금액__mean6", "카드이용한도금액_B1M__mean6", "카드이용한도금액_B2M__mean6",
        "CA한도금액__last", "CA한도금액__mean6", "CA한도금액__diff6",
        "잔액_신판평균한도소진율_r3m__last", "잔액_신판평균한도소진율_r3m__diff6",
        "잔액_신판ca최대한도소진율_r6m__last", "잔액_신판ca최대한도소진율_r6m__mean6",
        "청구금액_R6M__last", "청구금액_R6M__mean6",
        "할부금액_무이자_3M_R12M__last", "할부금액_무이자_3M_R12M__mean6",
        "할부건수_무이자_3M_R12M__last", "할부건수_무이자_3M_R12M__mean6",
        "할부금액_유이자_3M_R12M__last", "할부금액_유이자_3M_R12M__mean6",
        "할부금액_3M_R12M__last", "할부금액_3M_R12M__mean6",
        "할부금액_6M_R12M__mean6", "할부금액_12M_R12M__mean6",
        "이용금액_할부_R12M__mean6", "이용건수_할부_R12M__mean6",
        "이용금액_할부_무이자_R12M__mean6",
    ]
    needed_fg3 = [
        "traj_정상청구원금_B0M__floor6",
        "traj_정상청구원금_B0M__cv6",
        "정상청구원금_B0M__std6",
        "정상청구원금_B0M__min6",
        "정상청구원금_B0M__max6",
        "청구금액_R6M__min6",
        "청구금액_R6M__max6",
        "_2순위카드이용금액__min6",
        "_2순위카드이용금액__max6",
        "vip_고액청구x이자성잔액교차점수__min6",
        "rat_보유신용카드활성률__last",
    ]

    p_base = proc_dir / f"{split}_base.parquet"
    p_fg3 = proc_dir / f"{split}_fg003_vip_traj.parquet"
    p_fg2 = proc_dir / f"{split}_fg002_ratio.parquet"

    avail_b = _safe_available_cols(p_base, needed_base)
    df_b = pl.read_parquet(p_base, columns=avail_b)

    frames = [df_b]
    if p_fg3.exists():
        avail_3 = _safe_available_cols(p_fg3, needed_fg3)
        if avail_3:
            frames.append(pl.read_parquet(p_fg3, columns=avail_3))
    if p_fg2.exists():
        avail_2 = _safe_available_cols(p_fg2, ["rat_보유신용카드활성률__last", "rat_이자성여신잔액합계__mean6"])
        if avail_2:
            frames.append(pl.read_parquet(p_fg2, columns=[c for c in avail_2 if c not in df_b.columns]))

    d = pl.concat(frames, how="horizontal")
    del frames
    gc.collect()

    def _g(name: str, default: float = 0.0) -> np.ndarray:
        if name in d.columns:
            return np.nan_to_num(d[name].to_numpy().astype(np.float32), nan=default)
        return np.full(len(d), default, dtype=np.float32)

    c1_amt_m = np.maximum(_g("_1순위카드이용금액__mean6"), 0.0)
    c1_amt_l = np.maximum(_g("_1순위카드이용금액__last"), 0.0)
    c2_amt_m = np.maximum(_g("_2순위카드이용금액__mean6"), 0.0)
    c2_amt_min = np.maximum(_g("_2순위카드이용금액__min6"), 0.0)
    c2_amt_max = np.maximum(_g("_2순위카드이용금액__max6"), 0.0)
    c1_cnt_m = np.maximum(_g("_1순위카드이용건수__mean6"), 0.0)
    c2_cnt_m = np.maximum(_g("_2순위카드이용건수__mean6"), 0.0)
    c2_cnt_l = np.maximum(_g("_2순위카드이용건수__last"), 0.0)

    n_crd = np.maximum(_g("이용카드수_신용__mean6"), 0.0)
    n_val = np.maximum(_g("유효카드수_신용__mean6"), 0.0)
    bill_m = np.maximum(_g("정상청구원금_B0M__mean6"), 0.0)
    bill_min = np.maximum(_g("정상청구원금_B0M__min6"), 0.0)
    bill_std = np.maximum(_g("정상청구원금_B0M__std6"), 0.0)
    floor6 = np.maximum(_g("traj_정상청구원금_B0M__floor6"), 0.0)
    cv6 = np.maximum(_g("traj_정상청구원금_B0M__cv6"), 0.0)

    lim_m = np.maximum(_g("카드이용한도금액__mean6"), 0.0)
    ca_lim_m = np.maximum(_g("CA한도금액__mean6"), 0.0)
    ca_lim_d = _g("CA한도금액__diff6")
    util_r3_d = _g("잔액_신판평균한도소진율_r3m__diff6")
    util_ca_l = np.maximum(_g("잔액_신판ca최대한도소진율_r6m__last"), 0.0)

    r6_m = np.maximum(_g("청구금액_R6M__mean6"), 0.0)
    r6_min = np.maximum(_g("청구금액_R6M__min6"), 0.0)
    r6_max = np.maximum(_g("청구금액_R6M__max6"), 0.0)

    no_int_3m = np.maximum(_g("할부금액_무이자_3M_R12M__mean6"), 0.0)
    no_int_3m_cnt = np.maximum(_g("할부건수_무이자_3M_R12M__mean6"), 0.0)
    int_3m = np.maximum(_g("할부금액_유이자_3M_R12M__mean6"), 0.0)
    all_3m = np.maximum(_g("할부금액_3M_R12M__mean6"), 0.0)
    all_6m = np.maximum(_g("할부금액_6M_R12M__mean6"), 0.0)
    all_12m = np.maximum(_g("할부금액_12M_R12M__mean6"), 0.0)
    all_inst_amt = np.maximum(_g("이용금액_할부_R12M__mean6"), 0.0)
    all_inst_cnt = np.maximum(_g("이용건수_할부_R12M__mean6"), 0.0)

    single_amt_share = (c1_amt_m / (c1_amt_m + c2_amt_m + 1.0)).astype(np.float32)
    single_cnt_share = (c1_cnt_m / (c1_cnt_m + c2_cnt_m + 1.0)).astype(np.float32)

    out_cols: dict[str, np.ndarray] = {
        # --- True B 전용 포렌식 피처 (단일 카드 집중 + 저변동 고바닥 + 저한도 고소진) ---
        "vipb_2순위카드미이용_금액플래그": (c2_amt_max <= 0.0).astype(np.float32),
        "vipb_2순위카드미이용_건수플래그": (c2_cnt_l <= 0.0).astype(np.float32),
        "vipb_단일카드금액집중도": single_amt_share,
        "vipb_단일카드건수집중도": single_cnt_share,
        "vipb_1순위_대비_2순위_금액배율": (c1_amt_l / (c2_amt_min + 10.0)).astype(np.float32),
        "vipb_신용카드_활성집중비율": (n_crd / (n_val + 0.1)).astype(np.float32),
        "vipb_단일카드x고바닥청구점수": (single_amt_share * floor6 * np.log1p(bill_min)).astype(np.float32),
        "vipb_저변동고바닥점수": (floor6 / (cv6 + 0.05)).astype(np.float32),
        "vipb_바닥청구_대비_표준편차비율": (bill_min / (bill_std + 10.0)).astype(np.float32),
        "vipb_카드한도대비_바닥청구비율": (bill_min / (lim_m + 10.0)).astype(np.float32),
        "vipb_CA한도대비청구배율": (bill_m / (ca_lim_m + 10.0)).astype(np.float32),
        "vipb_CA한도대비신용한도비율": (ca_lim_m / (lim_m + 10.0)).astype(np.float32),
        "vipb_소진율상승x저변동지수": (util_r3_d / (cv6 + 0.05)).astype(np.float32),
        "vipb_단일카드x소진율상승": (single_amt_share * util_r3_d).astype(np.float32),
        "vipb_2순위건수xCA한도역수": (1.0 / ((c2_cnt_m + 1.0) * np.log1p(ca_lim_m + 1.0))).astype(np.float32),
        # --- True A 전용 포렌식 피처 (3M 무이자 할부 + 청구 안정성 + 한도 여력) ---
        "vipa_무이자3M비중_3M내부": (no_int_3m / (all_3m + 10.0)).astype(np.float32),
        "vipa_무이자3M비중_전체할부": (no_int_3m / (all_inst_amt + 10.0)).astype(np.float32),
        "vipa_무이자3M건수비중": (no_int_3m_cnt / (all_inst_cnt + 1.0)).astype(np.float32),
        "vipa_무이자3M_대비_유이자3M": (no_int_3m / (int_3m + 10.0)).astype(np.float32),
        "vipa_무이자3M_대비_장기할부": (no_int_3m / (all_6m + all_12m + 10.0)).astype(np.float32),
        "vipa_무이자3M_건당단가": (no_int_3m / (no_int_3m_cnt + 1.0)).astype(np.float32),
        "vipa_청구R6M_바닥유지율": (r6_min / (r6_max + 10.0)).astype(np.float32),
        "vipa_청구R6Mx여유한도점수": (np.log1p(r6_m) * np.maximum(1.0 - util_ca_l, 0.0)).astype(np.float32),
        "vipa_CA한도감소율": (ca_lim_d / (ca_lim_m + 10.0)).astype(np.float32),
        "vipa_무이자3Mx청구R6M": (np.log1p(no_int_3m) * np.log1p(r6_min)).astype(np.float32),
    }

    del d
    gc.collect()
    return pl.DataFrame(out_cols)


def compute_fold_peer_and_manifold_features(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    feat_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """단일 Fold 내부(Zero Leakage)에서:
    1) Peer-Group (이용금액대 x 한도5분위, 연령 x Life_Stage) 상대 Z-Score 및 Ratio
    2) VIP Manifold (Train 내부 A/B/C 중심점 및 Top-5 k-NN L2/Cosine 거리)
    를 fit 및 변환하여 반환한다.
    """
    name_to_idx = {n: i for i, n in enumerate(feat_names)}

    tr_blocks: list[np.ndarray] = []
    va_blocks: list[np.ndarray] = []
    te_blocks: list[np.ndarray] = []
    out_names: list[str] = []

    # ------------------------------------------------------------------
    # 1. Peer-Group Relative Z-Score (Fit strictly on Train Fold)
    # ------------------------------------------------------------------
    peer_cols = [c for c in PEER_TARGET_COLS if c in name_to_idx]
    spend_col = "이용금액대__last" if "이용금액대__last" in name_to_idx else None
    lim_col = "카드이용한도금액__mean6" if "카드이용한도금액__mean6" in name_to_idx else None

    if peer_cols and spend_col is not None:
        sp_idx = name_to_idx[spend_col]
        sp_tr = np.nan_to_num(x_tr[:, sp_idx], nan=-1.0).astype(np.int32)
        sp_va = np.nan_to_num(x_va[:, sp_idx], nan=-1.0).astype(np.int32)
        sp_te = np.nan_to_num(x_te[:, sp_idx], nan=-1.0).astype(np.int32)

        if lim_col is not None:
            l_idx = name_to_idx[lim_col]
            l_tr = np.nan_to_num(x_tr[:, l_idx], nan=0.0)
            l_va = np.nan_to_num(x_va[:, l_idx], nan=0.0)
            l_te = np.nan_to_num(x_te[:, l_idx], nan=0.0)
            qs = np.quantile(l_tr, [0.2, 0.4, 0.6, 0.8])
            q_tr = np.searchsorted(qs, l_tr).astype(np.int32)
            q_va = np.searchsorted(qs, l_va).astype(np.int32)
            q_te = np.searchsorted(qs, l_te).astype(np.int32)
        else:
            q_tr = np.zeros(len(x_tr), dtype=np.int32)
            q_va = np.zeros(len(x_va), dtype=np.int32)
            q_te = np.zeros(len(x_te), dtype=np.int32)

        g_tr_raw = sp_tr * 10 + q_tr
        g_va_raw = sp_va * 10 + q_va
        g_te_raw = sp_te * 10 + q_te
        uniq_g = np.unique(g_tr_raw)
        n_g = len(uniq_g)
        g_tr = np.clip(np.searchsorted(uniq_g, g_tr_raw), 0, max(n_g - 1, 0))
        g_va = np.clip(np.searchsorted(uniq_g, g_va_raw), 0, max(n_g - 1, 0))
        g_te = np.clip(np.searchsorted(uniq_g, g_te_raw), 0, max(n_g - 1, 0))
        # unseen group fallback용 마스크
        va_known = np.isin(g_va_raw, uniq_g)
        te_known = np.isin(g_te_raw, uniq_g)

        cnt_g = np.bincount(g_tr, minlength=n_g).astype(np.float64)
        p_idx_list = [name_to_idx[c] for c in peer_cols]

        z_tr = np.zeros((len(x_tr), len(p_idx_list)), dtype=np.float32)
        z_va = np.zeros((len(x_va), len(p_idx_list)), dtype=np.float32)
        z_te = np.zeros((len(x_te), len(p_idx_list)), dtype=np.float32)

        for j, c_idx in enumerate(p_idx_list):
            v_tr = np.nan_to_num(x_tr[:, c_idx], nan=0.0).astype(np.float64)
            v_va = np.nan_to_num(x_va[:, c_idx], nan=0.0).astype(np.float64)
            v_te = np.nan_to_num(x_te[:, c_idx], nan=0.0).astype(np.float64)

            g_mean_global = float(np.mean(v_tr))
            g_std_global = float(np.std(v_tr)) + 1e-4

            sum_g = np.bincount(g_tr, weights=v_tr, minlength=n_g)
            sum2_g = np.bincount(g_tr, weights=v_tr * v_tr, minlength=n_g)
            # Smoothed Bayesian shrinkage toward global mean/std (k=20)
            m_g = (sum_g + 20.0 * g_mean_global) / (cnt_g + 20.0)
            var_g = np.maximum((sum2_g + 20.0 * (g_std_global ** 2 + g_mean_global ** 2)) / (cnt_g + 20.0) - m_g ** 2, 1e-6)
            s_g = np.sqrt(var_g)

            z_tr[:, j] = np.clip((v_tr - m_g[g_tr]) / s_g[g_tr], -10.0, 10.0).astype(np.float32)
            va_m = np.where(va_known, m_g[g_va], g_mean_global)
            va_s = np.where(va_known, s_g[g_va], g_std_global)
            te_m = np.where(te_known, m_g[g_te], g_mean_global)
            te_s = np.where(te_known, s_g[g_te], g_std_global)
            z_va[:, j] = np.clip((v_va - va_m) / va_s, -10.0, 10.0).astype(np.float32)
            z_te[:, j] = np.clip((v_te - te_m) / te_s, -10.0, 10.0).astype(np.float32)
            out_names.append(f"peer_z__{peer_cols[j]}")

        tr_blocks.append(z_tr)
        va_blocks.append(z_va)
        te_blocks.append(z_te)

    # ------------------------------------------------------------------
    # 2. Fold-Internal VIP Manifold Distances (A/B/C Centroids + k-NN)
    # ------------------------------------------------------------------
    m_cols = [c for c in MANIFOLD_CANDIDATE_COLS if c in name_to_idx]
    if len(m_cols) >= 6 and np.sum(y_tr == 0) >= 3 and np.sum(y_tr == 1) >= 2 and np.sum(y_tr == 2) >= 10:
        m_idx = [name_to_idx[c] for c in m_cols]
        xm_tr = np.nan_to_num(x_tr[:, m_idx], nan=0.0).astype(np.float32)
        xm_va = np.nan_to_num(x_va[:, m_idx], nan=0.0).astype(np.float32)
        xm_te = np.nan_to_num(x_te[:, m_idx], nan=0.0).astype(np.float32)

        # Robust signed-log1p + Train-only Z-score standardization
        xm_tr = np.sign(xm_tr) * np.log1p(np.abs(xm_tr))
        xm_va = np.sign(xm_va) * np.log1p(np.abs(xm_va))
        xm_te = np.sign(xm_te) * np.log1p(np.abs(xm_te))

        mu = np.mean(xm_tr, axis=0, keepdims=True)
        sd = np.maximum(np.std(xm_tr, axis=0, keepdims=True), 1e-4)
        xm_tr = np.clip((xm_tr - mu) / sd, -8.0, 8.0)
        xm_va = np.clip((xm_va - mu) / sd, -8.0, 8.0)
        xm_te = np.clip((xm_te - mu) / sd, -8.0, 8.0)

        # Robust Medians for A(0), B(1), C(2)
        cent_a = np.median(xm_tr[y_tr == 0], axis=0, keepdims=True)
        cent_b = np.median(xm_tr[y_tr == 1], axis=0, keepdims=True)
        cent_c = np.median(xm_tr[y_tr == 2], axis=0, keepdims=True)

        # Train A, B prototypes for Top-5 k-NN L2 distance (very fast: ~130 A & ~19 B)
        prot_a = xm_tr[y_tr == 0]
        prot_b = xm_tr[y_tr == 1]
        k_a = min(5, len(prot_a))
        k_b = min(5, len(prot_b))

        def _calc_manifold_feats(mat: np.ndarray, is_train: bool = False) -> np.ndarray:
            d_ca = np.linalg.norm(mat - cent_a, axis=1).astype(np.float32)
            d_cb = np.linalg.norm(mat - cent_b, axis=1).astype(np.float32)
            d_cc = np.linalg.norm(mat - cent_c, axis=1).astype(np.float32)

            # Cosine similarity to A and B centroids
            n_mat = np.maximum(np.linalg.norm(mat, axis=1), 1e-6)
            cos_a = ((mat @ cent_a.T).ravel() / (n_mat * max(float(np.linalg.norm(cent_a)), 1e-6))).astype(np.float32)
            cos_b = ((mat @ cent_b.T).ravel() / (n_mat * max(float(np.linalg.norm(cent_b)), 1e-6))).astype(np.float32)

            # Chunked Top-k L2 to prot_a & prot_b (memory-safe)
            n_m = len(mat)
            knn_a = np.zeros(n_m, dtype=np.float32)
            knn_b = np.zeros(n_m, dtype=np.float32)
            pa2 = np.sum(prot_a ** 2, axis=1).reshape(1, -1)
            pb2 = np.sum(prot_b ** 2, axis=1).reshape(1, -1)
            chunk = 50_000
            for s in range(0, n_m, chunk):
                e = min(s + chunk, n_m)
                sub = mat[s:e]
                s2 = np.sum(sub ** 2, axis=1, keepdims=True)
                da2 = np.maximum(s2 + pa2 - 2.0 * (sub @ prot_a.T), 0.0)
                db2 = np.maximum(s2 + pb2 - 2.0 * (sub @ prot_b.T), 0.0)
                if is_train:
                    # 자기 자신(거리 ~ 0)을 제외하기 위해 k+1개 중 가장 작은 1개 제외 가능
                    da_sorted = np.partition(np.sqrt(da2), kth=min(k_a, da2.shape[1] - 1), axis=1)
                    db_sorted = np.partition(np.sqrt(db2), kth=min(k_b, db2.shape[1] - 1), axis=1)
                    knn_a[s:e] = np.mean(da_sorted[:, :k_a], axis=1)
                    knn_b[s:e] = np.mean(db_sorted[:, :k_b], axis=1)
                else:
                    da_sorted = np.partition(np.sqrt(da2), kth=k_a - 1, axis=1)[:, :k_a]
                    db_sorted = np.partition(np.sqrt(db2), kth=k_b - 1, axis=1)[:, :k_b]
                    knn_a[s:e] = np.mean(da_sorted, axis=1)
                    knn_b[s:e] = np.mean(db_sorted, axis=1)

            ratio_b_c = (d_cb / (d_cc + 0.1)).astype(np.float32)
            ratio_b_a = (d_cb / (d_ca + 0.1)).astype(np.float32)
            margin_b_c = (d_cc - d_cb).astype(np.float32)
            margin_a_c = (d_cc - d_ca).astype(np.float32)
            return np.column_stack(
                [d_ca, d_cb, d_cc, cos_a, cos_b, knn_a, knn_b, ratio_b_c, ratio_b_a, margin_b_c, margin_a_c]
            ).astype(np.float32)

        tr_blocks.append(_calc_manifold_feats(xm_tr, is_train=True))
        va_blocks.append(_calc_manifold_feats(xm_va, is_train=False))
        te_blocks.append(_calc_manifold_feats(xm_te, is_train=False))
        out_names.extend(
            [
                "mfd_dist_cent_A",
                "mfd_dist_cent_B",
                "mfd_dist_cent_C",
                "mfd_cos_cent_A",
                "mfd_cos_cent_B",
                "mfd_knn5_A",
                "mfd_knn5_B",
                "mfd_ratio_B_over_C",
                "mfd_ratio_B_over_A",
                "mfd_margin_C_minus_B",
                "mfd_margin_C_minus_A",
            ]
        )

    if not tr_blocks:
        return (
            np.zeros((len(x_tr), 0), dtype=np.float32),
            np.zeros((len(x_va), 0), dtype=np.float32),
            np.zeros((len(x_te), 0), dtype=np.float32),
            [],
        )

    return (
        np.hstack(tr_blocks).astype(np.float32),
        np.hstack(va_blocks).astype(np.float32),
        np.hstack(te_blocks).astype(np.float32),
        out_names,
    )


def build_fg005_features() -> dict[str, int]:
    """fg_005_forensics_wide_group 전체 구축 (train/test_fg005_forensics_wide.parquet)."""
    t0 = time.time()
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    months: list[int] = [int(m) for m in cfg["project"]["months"]]

    with (proc_dir / "base_feature_meta.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)

    counts: dict[str, int] = {}
    for split in ("train", "test"):
        s_t0 = time.time()
        base_ids = pl.read_parquet(proc_dir / f"{split}_base.parquet", columns=["ID"])
        n_rows = len(base_ids)

        print(f"[fg_005] {split} 11개월 복원 시계열 + Wide 6M 구축 중 (N={n_rows:,})...")
        df_ts_w6 = _build_ts11_and_wide6_for_split(
            raw_dir / split, split, months, n_rows, base_ids, base_meta
        )
        print(f"  -> 11M+Wide 완료: {df_ts_w6.shape[1] - 1}개 피처 | RAM {get_process_memory_mb():.0f} MB")

        print(f"[fg_005] {split} True B/A 전용 포렌식 피처 구축 중...")
        df_vip = _build_vip_forensics_from_processed(proc_dir, split)

        df_all = pl.concat([df_ts_w6, df_vip], how="horizontal")
        del df_ts_w6, df_vip
        gc.collect()

        out_path = proc_dir / f"{split}_fg005_forensics_wide.parquet"
        df_all.write_parquet(out_path, compression="zstd")
        n_feats = df_all.shape[1] - 1
        counts[split] = n_feats
        print(
            f"[fg_005] {split} 저장 완료: {out_path.name} ({n_rows:,} x {n_feats}) "
            f"| {time.time() - s_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del df_all
        gc.collect()

    print(f"[fg_005] 전체 구축 완료 (총 {(time.time() - t0)/60:.1f}분)")
    return counts


if __name__ == "__main__":
    build_fg005_features()
