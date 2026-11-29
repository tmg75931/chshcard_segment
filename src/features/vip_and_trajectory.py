"""Phase 1 고밀도 도메인·VIP·궤적·채널/마케팅 파생변수 파이프라인 (fg_003_vip_traj).

01_eda_and_domain_insights.ipynb Section 6~8 분석 결과를 반영하여:
1. A(일시불 프레스티지형) vs B(할부·현금서비스·여신 헤비유저형) vs C 경계 정밀 분리 비율 (`vip_*`):
   - 이자성 여신 레버리지, 추정 이자수익 기여도 프록시(잔액 x 이자율), 한도 압박·신용여력 지수,
     고액 소비 밀도, 포인트·마일 적립 효율, 선입금/연체/리볼빙 시그널
2. 6개월 궤적 형상(Trajectory Shape) 고도화 (`traj_*`):
   - 핵심 동적 지표에 대한 6개월 선형 추세 기울기(`slope6`), 변동계수(`cv6`),
     피크 지속률(`sustain6 = mean6 / max6`, `floor6 = min6 / max6`),
     단기 급변(`mom1m = m201812 - m201811`), 하반기/상반기 배율(`r3_over_f3`)
3. 미활용 도메인 `6.채널정보` 및 `7.마케팅정보` 6개월 시계열·집계 피처 (`ch_*`, `mkt_*`)
4. 학습기 내부에서 무누수 호출 가능한 Extreme-Tail 복합 축(`Scale Score`, `Credit-Leverage Score`) 유틸 제공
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

from src.data.cleaners import (
    NEGATIVE_SENTINELS,
    POSITIVE_DATE_SENTINELS,
    clean_domain_lazy_or_df,
    scan_domain_metadata,
)
from src.utils.config import get_process_memory_mb, load_config, resolve_path

# 6개월 궤적 형상(slope6, cv6, floor6, sustain6, mom1m, r3_over_f3) 산출 대상 핵심 동적 컬럼
TRAJECTORY_SHAPE_COLS: dict[str, list[str]] = {
    "1.회원정보": [
        "이용금액_R3M_신용체크",
        "이용금액_R3M_신용",
        "_1순위카드이용금액",
        "_2순위카드이용금액",
        "유효카드수_신용",
    ],
    "2.신용정보": [
        "카드이용한도금액",
        "CA한도금액",
        "상향가능한도금액",
        "CA이자율_할인전",
        "CL이자율_할인전",
    ],
    "3.승인매출정보": [
        "이용금액_일시불_B0M",
        "이용금액_할부_B0M",
        "이용금액_할부_유이자_B0M",
        "이용금액_CA_B0M",
        "이용금액_체크_B0M",
        "이용금액_카드론_B0M",
        "이용금액_일시불_R12M",
        "이용금액_할부_R12M",
        "이용금액_CA_R12M",
        "이용금액_해외",
        "쇼핑_백화점_이용금액",
        "이용가맹점수",
        "이용금액_온라인_B0M",
        "이용금액_오프라인_B0M",
        "정상청구원금_B0M",
        "정상청구원금_B2M",
        "정상청구원금_B5M",
        "선입금원금_B0M",
        "연체입금원금_B0M",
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
        "잔액_신판평균한도소진율_r6m",
        "잔액_신판최대한도소진율_r6m",
        "잔액_신판ca평균한도소진율_r6m",
        "혜택수혜율_R3M",
    ],
}

# Fold 내부 Extreme-Tail 복합 축 계산을 위한 후보 피처명 (존재하는 컬럼만 자동 선택)
TAIL_SCALE_CANDIDATES: list[str] = [
    "rat_연간R12M신판체크총이용액__last",
    "rat_연간복원정상청구원금합__last",
    "정상청구원금_B0M__mean6",
    "청구금액_B0__mean6",
    "평잔_6M__mean6",
    "이용금액_R3M_신용체크__mean6",
    "카드이용한도금액__last",
]

TAIL_LEVERAGE_CANDIDATES: list[str] = [
    "rat_이자성여신잔액합계__mean6",
    "rat_잔액중이자성여신비중__mean6",
    "rat_한도대비총잔액비율__mean6",
    "rat_승인중할부비중__mean6",
    "rat_승인중현금대출비중__mean6",
    "잔액_신판평균한도소진율_r6m__last",
    "vip_이자성대비일시불잔액비율__mean6",
    "vip_추정월이자수익프록시__mean6",
]


def _clean_numeric_exprs(cols: list[str]) -> list[pl.Expr]:
    sentinels_f64 = [float(x) for x in (NEGATIVE_SENTINELS + POSITIVE_DATE_SENTINELS + [-99])]
    return [
        pl.when(pl.col(c).cast(pl.Float64).is_in(sentinels_f64))
        .then(None)
        .otherwise(pl.col(c))
        .cast(pl.Float32)
        .alias(c)
        for c in cols
    ]


def _safe_available_cols(parquet_path: Path, desired: list[str]) -> list[str]:
    schema_names = set(pq.read_schema(parquet_path).names)
    return [c for c in desired if c in schema_names]


def _build_vip_ratios_for_split(raw_split_dir: Path, months: list[int]) -> dict[str, np.ndarray]:
    """매월 A vs B vs C 정밀 분리용 VIP 교차 비율 + 추정 이자수익 프록시 산출 후 6개월 요약."""
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])

    ratio_names: list[str] = []
    monthly_mats: list[np.ndarray] = []

    for m in months:
        p_mem = raw_split_dir / "1.회원정보" / f"{m}_{split_name}_회원정보.parquet"
        p_crd = raw_split_dir / "2.신용정보" / f"{m}_{split_name}_신용정보.parquet"
        p_apr = raw_split_dir / "3.승인매출정보" / f"{m}_{split_name}_승인매출정보.parquet"
        p_bil = raw_split_dir / "4.청구입금정보" / f"{m}_{split_name}_청구정보.parquet"
        p_bal = raw_split_dir / "5.잔액정보" / f"{m}_{split_name}_잔액정보.parquet"

        mem_cols = _safe_available_cols(
            p_mem, ["ID", "이용금액_R3M_신용체크", "_1순위카드이용금액", "_2순위카드이용금액", "유효카드수_신용"]
        )
        crd_cols = _safe_available_cols(
            p_crd,
            [
                "카드이용한도금액",
                "CA한도금액",
                "상향가능한도금액",
                "CA이자율_할인전",
                "CL이자율_할인전",
                "RV일시불이자율_할인전",
            ],
        )
        apr_cols = _safe_available_cols(
            p_apr,
            [
                "이용금액_일시불_B0M",
                "이용금액_할부_B0M",
                "이용금액_할부_유이자_B0M",
                "이용금액_CA_B0M",
                "이용금액_카드론_B0M",
                "이용금액_체크_B0M",
                "이용금액_일시불_R12M",
                "이용금액_할부_R12M",
                "이용금액_CA_R12M",
                "이용금액_체크_R12M",
                "이용금액_해외",
                "쇼핑_백화점_이용금액",
                "여유_항공이용금액",
                "여유_여행이용금액",
                "여유_숙박이용금액",
                "이용가맹점수",
                "_1순위업종_이용금액",
                "정상청구원금_B0M",
                "정상청구원금_B2M",
                "정상청구원금_B5M",
                "선입금원금_B0M",
                "연체입금원금_B0M",
            ],
        )
        bil_cols = _safe_available_cols(
            p_bil,
            [
                "청구금액_B0",
                "청구금액_R6M",
                "포인트_적립포인트_R12M",
                "마일_적립포인트_R12M",
                "혜택수혜금액_R3M",
            ],
        )
        bal_cols = _safe_available_cols(
            p_bal,
            [
                "잔액_일시불_B0M",
                "잔액_할부_B0M",
                "잔액_현금서비스_B0M",
                "잔액_리볼빙일시불이월_B0M",
                "잔액_리볼빙CA이월_B0M",
                "잔액_카드론_B0M",
                "RV_최대잔액_R12M",
                "월중평잔",
                "평잔_6M",
            ],
        )

        mem = pl.read_parquet(p_mem, columns=mem_cols)
        assert mem["ID"].equals(base_ids["ID"]), f"{p_mem} ID 정렬 불일치!"
        d = pl.concat(
            [
                mem.drop("ID"),
                pl.read_parquet(p_crd, columns=crd_cols),
                pl.read_parquet(p_apr, columns=apr_cols),
                pl.read_parquet(p_bil, columns=bil_cols),
                pl.read_parquet(p_bal, columns=bal_cols),
            ],
            how="horizontal",
        )
        d = d.with_columns(_clean_numeric_exprs(d.columns))

        def _c(name: str) -> pl.Expr:
            if name in d.columns:
                return pl.col(name).clip(0.0).fill_null(0.0)
            return pl.lit(0.0, dtype=pl.Float32)

        lump = _c("이용금액_일시불_B0M")
        inst = _c("이용금액_할부_B0M")
        inst_int = _c("이용금액_할부_유이자_B0M")
        ca_amt = _c("이용금액_CA_B0M")
        cl_amt = _c("이용금액_카드론_B0M")
        tot_credit = lump + inst + ca_amt + cl_amt
        r12_total = _c("이용금액_일시불_R12M") + _c("이용금액_할부_R12M") + _c("이용금액_체크_R12M")

        bal_lump = _c("잔액_일시불_B0M")
        bal_inst = _c("잔액_할부_B0M")
        bal_ca = _c("잔액_현금서비스_B0M")
        bal_rv = _c("잔액_리볼빙일시불이월_B0M") + _c("잔액_리볼빙CA이월_B0M")
        bal_cl = _c("잔액_카드론_B0M")
        interest_bal = bal_inst + bal_ca + bal_rv + bal_cl

        lim = _c("카드이용한도금액")
        ca_lim = _c("CA한도금액")
        up_lim = _c("상향가능한도금액")
        bill_b0 = _c("청구금액_B0")
        ann_bill_orig = _c("정상청구원금_B0M") + _c("정상청구원금_B2M") + _c("정상청구원금_B5M")
        avg_bal6 = _c("평잔_6M")

        # 추정 월간 이자수익 프록시 (카드사 내부 수익성/세그먼트 기여 핵심 시그널)
        est_interest_rev = (
            bal_ca * (_c("CA이자율_할인전") / 100.0)
            + bal_cl * (_c("CL이자율_할인전") / 100.0)
            + bal_rv * (_c("RV일시불이자율_할인전") / 100.0)
            + bal_inst * 0.12
        ) / 12.0

        prem = (
            _c("쇼핑_백화점_이용금액")
            + _c("이용금액_해외")
            + _c("여유_항공이용금액")
            + _c("여유_여행이용금액")
            + _c("여유_숙박이용금액")
        )

        vip_df = d.select(
            [
                (interest_bal / (bal_lump + 10.0)).cast(pl.Float32).alias("vip_이자성대비일시불잔액비율"),
                ((inst + ca_amt + cl_amt) / (lump + 10.0)).cast(pl.Float32).alias("vip_여신승인대비일시불비율"),
                ((bal_ca + bal_cl + bal_rv) / (lim + 10.0)).cast(pl.Float32).alias("vip_고금리여신한도소진율"),
                (est_interest_rev).cast(pl.Float32).alias("vip_추정월이자수익프록시"),
                (est_interest_rev / (bill_b0 + 10.0)).cast(pl.Float32).alias("vip_청구대비이자수익비중"),
                (avg_bal6 / (lim + 10.0)).cast(pl.Float32).alias("vip_한도대비평잔6M비율"),
                (ann_bill_orig / (lim + 10.0)).cast(pl.Float32).alias("vip_한도대비연간복원청구배율"),
                (bill_b0 / (up_lim + 10.0)).cast(pl.Float32).alias("vip_상향여력대비청구압박률"),
                (ca_lim / (lim + 10.0)).cast(pl.Float32).alias("vip_총한도중CA한도비중"),
                (lump / (_c("이용가맹점수") + 1.0)).cast(pl.Float32).alias("vip_가맹점당일시불평균금액"),
                (_c("_1순위업종_이용금액") / (tot_credit + 10.0)).cast(pl.Float32).alias("vip_1순위업종집중도"),
                (prem / (bill_b0 + 10.0)).cast(pl.Float32).alias("vip_청구대비프리미엄소비비중"),
                (_c("포인트_적립포인트_R12M") / (r12_total + 10.0)).cast(pl.Float32).alias("vip_R12M포인트적립률"),
                (_c("마일_적립포인트_R12M") / (r12_total + 10.0)).cast(pl.Float32).alias("vip_R12M마일리지적립률"),
                (_c("선입금원금_B0M") / (_c("정상청구원금_B0M") + 10.0)).cast(pl.Float32).alias("vip_정상청구대비선입금비율"),
                (_c("RV_최대잔액_R12M") / (lim + 10.0)).cast(pl.Float32).alias("vip_한도대비RV최대잔액비율"),
                (
                    (_c("_1순위카드이용금액") - _c("_2순위카드이용금액")) / (_c("이용금액_R3M_신용체크") + 10.0)
                )
                .cast(pl.Float32)
                .alias("vip_1_2순위카드이용격차비율"),
                (
                    (inst_int + ca_amt + cl_amt) / (tot_credit + 10.0)
                )
                .cast(pl.Float32)
                .alias("vip_유이자여신승인집중도"),
                (
                    (_c("이용금액_할부_R12M") + _c("이용금액_CA_R12M")) / (_c("이용금액_일시불_R12M") + 10.0)
                )
                .cast(pl.Float32)
                .alias("vip_R12M일시불대비할부CA배율"),
                (
                    (bill_b0 * (interest_bal / (bal_lump + interest_bal + 10.0)))
                )
                .cast(pl.Float32)
                .alias("vip_고액청구x이자성잔액교차점수"),
            ]
        )
        if not ratio_names:
            ratio_names = list(vip_df.columns)
        arr = np.nan_to_num(vip_df.to_numpy().astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        monthly_mats.append(arr)
        del mem, d, vip_df
        gc.collect()

    tensor = np.stack(monthly_mats, axis=1)  # (N, 6, R)
    del monthly_mats

    t_vec = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float32).reshape(1, 6, 1)
    t_denom = float(np.sum(t_vec**2))  # 17.5

    last_v = tensor[:, -1, :]
    mean_v = np.mean(tensor, axis=1, dtype=np.float32)
    max_v = np.max(tensor, axis=1)
    min_v = np.min(tensor, axis=1)
    slope_v = (np.sum(tensor * t_vec, axis=1) / t_denom).astype(np.float32)

    out: dict[str, np.ndarray] = {}
    for j, rname in enumerate(ratio_names):
        out[f"{rname}__last"] = last_v[:, j]
        out[f"{rname}__mean6"] = mean_v[:, j]
        out[f"{rname}__max6"] = max_v[:, j]
        out[f"{rname}__min6"] = min_v[:, j]
        out[f"{rname}__slope6"] = slope_v[:, j]
    del tensor
    gc.collect()
    return out


def _build_trajectory_shape_for_split(raw_split_dir: Path, months: list[int]) -> dict[str, np.ndarray]:
    """핵심 동적 변수의 6개월 궤적 형상(slope6, cv6, sustain6, floor6, mom1m, r3_over_f3) 벡터화 산출."""
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])

    suffix_map = {
        "1.회원정보": "회원정보",
        "2.신용정보": "신용정보",
        "3.승인매출정보": "승인매출정보",
        "4.청구입금정보": "청구정보",
        "5.잔액정보": "잔액정보",
        "8.성과정보": "성과정보",
    }
    t_vec = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float32).reshape(1, 6, 1)
    t_denom = float(np.sum(t_vec**2))
    out: dict[str, np.ndarray] = {}

    for dom, cols in TRAJECTORY_SHAPE_COLS.items():
        sfx = suffix_map[dom]
        p0 = raw_split_dir / dom / f"{months[0]}_{split_name}_{sfx}.parquet"
        avail_cols = _safe_available_cols(p0, cols)
        if not avail_cols:
            continue

        mats = []
        for m in months:
            fpath = raw_split_dir / dom / f"{m}_{split_name}_{sfx}.parquet"
            df_m = pl.read_parquet(fpath, columns=["ID"] + avail_cols)
            assert df_m["ID"].equals(base_ids["ID"])
            df_m = df_m.drop("ID").with_columns(_clean_numeric_exprs(avail_cols))
            mats.append(df_m.to_numpy().astype(np.float32, copy=False))
            del df_m

        tensor = np.stack(mats, axis=1)  # (N, 6, C)
        del mats

        with np.errstate(invalid="ignore", divide="ignore"):
            mean6 = np.nanmean(tensor, axis=1).astype(np.float32)
            std6 = np.nanstd(tensor, axis=1).astype(np.float32)
            max6 = np.nanmax(tensor, axis=1).astype(np.float32)
            min6 = np.nanmin(tensor, axis=1).astype(np.float32)
            f3 = np.nanmean(tensor[:, :3, :], axis=1).astype(np.float32)
            r3 = np.nanmean(tensor[:, 3:, :], axis=1).astype(np.float32)

            # 결측은 고객별 평균으로 대체해 선형 기울기 안정 계산
            filled = np.where(np.isnan(tensor), mean6[:, None, :], tensor)
            filled = np.nan_to_num(filled, nan=0.0)
            slope6 = (np.sum(filled * t_vec, axis=1) / t_denom).astype(np.float32)

            cv6 = np.nan_to_num(std6 / (np.abs(mean6) + 10.0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            sustain6 = np.nan_to_num(mean6 / (np.abs(max6) + 10.0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            floor6 = np.nan_to_num(min6 / (np.abs(max6) + 10.0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            mom1m = np.nan_to_num(tensor[:, -1, :] - tensor[:, -2, :], nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32
            )
            r3_over_f3 = np.nan_to_num((r3 + 10.0) / (np.abs(f3) + 10.0), nan=1.0, posinf=1.0, neginf=1.0).astype(
                np.float32
            )

        for j, cname in enumerate(avail_cols):
            out[f"traj_{cname}__slope6"] = slope6[:, j]
            out[f"traj_{cname}__cv6"] = cv6[:, j]
            out[f"traj_{cname}__sustain6"] = sustain6[:, j]
            out[f"traj_{cname}__floor6"] = floor6[:, j]
            out[f"traj_{cname}__mom1m"] = mom1m[:, j]
            out[f"traj_{cname}__r3_over_f3"] = r3_over_f3[:, j]

        del tensor, filled
        gc.collect()

    return out


def _build_channel_marketing_for_split(
    raw_split_dir: Path,
    months: list[int],
    meta: dict,
    selected_dyn_map: dict[str, list[str]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """기존 fg_001/fg_002에서 제외되었던 6.채널정보 & 7.마케팅정보의 6개월 동적 집계 파생."""
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])

    target_domains = [
        ("6.채널정보", "채널정보", "ch"),
        ("7.마케팅정보", "마케팅정보", "mkt"),
    ]
    out: dict[str, np.ndarray] = {}
    used_dyn_map: dict[str, list[str]] = {}

    for dom, sfx, pfx in target_domains:
        consts = meta["constant_cols"].get(dom, [])
        nom_vocab = meta["nominal_vocab"]
        mats = []
        num_cols: list[str] = []

        for m in months:
            fpath = raw_split_dir / dom / f"{m}_{split_name}_{sfx}.parquet"
            df_m = pl.read_parquet(fpath)
            assert df_m["ID"].equals(base_ids["ID"])
            df_m, n_cols, _ = clean_domain_lazy_or_df(df_m, consts, nom_vocab)
            if not num_cols:
                num_cols = n_cols
            mats.append(df_m.select(num_cols).to_numpy().astype(np.float32, copy=False))
            del df_m

        if not num_cols:
            used_dyn_map[dom] = []
            continue

        tensor = np.stack(mats, axis=1)  # (N, 6, C)
        del mats

        with np.errstate(invalid="ignore"):
            std6 = np.nan_to_num(np.nanstd(tensor, axis=1), nan=0.0).astype(np.float32)
            max6 = np.nan_to_num(np.nanmax(tensor, axis=1), nan=0.0).astype(np.float32)
            f3 = np.nan_to_num(np.nanmean(tensor[:, :3, :], axis=1), nan=0.0).astype(np.float32)
            r3 = np.nan_to_num(np.nanmean(tensor[:, 3:, :], axis=1), nan=0.0).astype(np.float32)
            mom3m = (r3 - f3).astype(np.float32)
            pos_cnt = (np.nan_to_num(tensor, nan=0.0) > 0.0).sum(axis=1).astype(np.float32)

        # Train에서 결정된 동적 컬럼 목록을 Test에도 동일하게 적용 (Zero Test Leakage)
        if selected_dyn_map is not None:
            keep_set = set(selected_dyn_map.get(dom, []))
            kept_names = [c for c in num_cols if c in keep_set]
        else:
            kept_names = [cname for j, cname in enumerate(num_cols) if float(np.max(std6[:, j])) > 1e-6]
        used_dyn_map[dom] = kept_names
        kept_set = set(kept_names)

        for j, cname in enumerate(num_cols):
            if cname in kept_set:
                out[f"{pfx}_{cname}__std6"] = std6[:, j]
                out[f"{pfx}_{cname}__max6"] = max6[:, j]
                out[f"{pfx}_{cname}__mom3m"] = mom3m[:, j]
                out[f"{pfx}_{cname}__pos_cnt6"] = pos_cnt[:, j]

        out[f"{pfx}_active_cols_cnt__last"] = (np.nan_to_num(tensor[:, -1, :], nan=0.0) > 0.0).sum(axis=1).astype(
            np.float32
        )
        out[f"{pfx}_active_cols_cnt__mean6"] = (
            (np.nan_to_num(tensor, nan=0.0) > 0.0).sum(axis=2).mean(axis=1).astype(np.float32)
        )
        del tensor
        gc.collect()

    return out, used_dyn_map


def compute_fold_tail_axis_features(
    x_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    feat_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Fold Train 내부 분포만으로 Extreme-Tail 복합 축(VIP Scale, Credit-Leverage, 교차항) 무누수 산출."""
    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    scale_idx = [name_to_idx[c] for c in TAIL_SCALE_CANDIDATES if c in name_to_idx]
    lev_idx = [name_to_idx[c] for c in TAIL_LEVERAGE_CANDIDATES if c in name_to_idx]

    if not scale_idx or not lev_idx:
        empty_tr = np.zeros((len(x_tr), 0), dtype=np.float32)
        empty_va = np.zeros((len(x_va), 0), dtype=np.float32)
        empty_te = np.zeros((len(x_te), 0), dtype=np.float32)
        return empty_tr, empty_va, empty_te, []

    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(clean) * np.log1p(np.abs(clean))

    def _fit_axis(col_indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tr_z = np.zeros(len(x_tr), dtype=np.float64)
        va_z = np.zeros(len(x_va), dtype=np.float64)
        te_z = np.zeros(len(x_te), dtype=np.float64)
        for ci in col_indices:
            v_tr = _signed_log1p(x_tr[:, ci])
            v_va = _signed_log1p(x_va[:, ci])
            v_te = _signed_log1p(x_te[:, ci])
            mu = float(np.mean(v_tr))
            sd = float(np.std(v_tr))
            if sd < 1e-6:
                continue
            tr_z += np.clip((v_tr - mu) / sd, -6.0, 10.0)
            va_z += np.clip((v_va - mu) / sd, -6.0, 10.0)
            te_z += np.clip((v_te - mu) / sd, -6.0, 10.0)
        denom = float(len(col_indices))
        return tr_z / denom, va_z / denom, te_z / denom

    sc_tr, sc_va, sc_te = _fit_axis(scale_idx)
    lv_tr, lv_va, lv_te = _fit_axis(lev_idx)

    def _pack(sc: np.ndarray, lv: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                sc,
                lv,
                sc * lv,
                sc - lv,
                sc / (np.abs(lv) + 1.0),
            ]
        ).astype(np.float32)

    out_names = [
        "fold_tail_scale_z",
        "fold_tail_leverage_z",
        "fold_tail_scale_x_leverage",
        "fold_tail_scale_minus_leverage",
        "fold_tail_scale_per_leverage",
    ]
    return _pack(sc_tr, lv_tr), _pack(sc_va, lv_va), _pack(sc_te, lv_te), out_names


def build_fg003_for_split(
    raw_split_dir: Path,
    months: list[int],
    meta: dict,
    selected_dyn_map: dict[str, list[str]] | None = None,
) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])

    vip_cols = _build_vip_ratios_for_split(raw_split_dir, months)
    traj_cols = _build_trajectory_shape_for_split(raw_split_dir, months)
    ch_mkt_cols, dyn_map = _build_channel_marketing_for_split(
        raw_split_dir, months, meta, selected_dyn_map=selected_dyn_map
    )

    merged: dict[str, pl.Series] = {"ID": base_ids["ID"]}
    for d_part in (vip_cols, traj_cols, ch_mkt_cols):
        for k, v in d_part.items():
            clean_v = np.nan_to_num(v.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
            merged[k] = pl.Series(k, clean_v)
    return pl.DataFrame(merged), dyn_map


def build_fg003_features() -> None:
    t0 = time.time()
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    months = cfg["project"]["months"]

    meta = scan_domain_metadata(raw_dir, interim_dir / "domain_metadata.json")
    print("[Phase 1] fg_003_vip_traj (VIP A/B 분리 비율 + 6M 궤적 형상 + 채널/마케팅 파생) 생성 중...")

    tr_df, tr_dyn_map = build_fg003_for_split(raw_dir / "train", months, meta, selected_dyn_map=None)
    te_df, _ = build_fg003_for_split(raw_dir / "test", months, meta, selected_dyn_map=tr_dyn_map)

    # Train 기준 완전 상수 컬럼만 제거하고 Train/Test 동일 스키마 정렬
    keep_cols = ["ID"] + [c for c in tr_df.columns if c != "ID" and c in te_df.columns and tr_df[c].n_unique() > 1]
    tr_df = tr_df.select(keep_cols)
    te_df = te_df.select(keep_cols)

    tr_df.write_parquet(processed_dir / "train_fg003_vip_traj.parquet")
    te_df.write_parquet(processed_dir / "test_fg003_vip_traj.parquet")

    print(
        f"  -> fg_003 완료: {len(keep_cols) - 1:,}개 피처 | "
        f"소요 {time.time() - t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
    )
    del tr_df, te_df
    gc.collect()


if __name__ == "__main__":
    build_fg003_features()
