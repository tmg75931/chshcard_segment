"""GPU-First 고사양 전체 파이프라인 원클릭 오케스트레이터 (데이터 전처리 -> fg_001~003 -> exp_008a~014 -> exp_015 앙상블 및 제출 검증).

사용법:
    .venv\\Scripts\\python.exe scripts/run_gpu_v2_pipeline.py
    .venv\\Scripts\\python.exe scripts/run_gpu_v2_pipeline.py --milestone1   # 1차 마일스톤(GBDT 3종 + VIP v2 + 앙상블)만 우선 실행
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_grand_ensemble_v2 import main as run_grand_ensemble_v2
from scripts.run_experiment import V2_PIPELINE_EXPS, run_single_experiment
from src.data.build_base_dataset import build_base_datasets
from src.data.make_folds import create_fixed_folds
from src.features.domain_timeseries import build_all_engineered_features
from src.features.vip_and_trajectory import build_fg003_features
from src.utils.config import load_config, resolve_path
from src.utils.hardware import get_hardware_summary

MILESTONE1_EXPS = [
    "exp_008a",
    "exp_008b",
    "exp_009a",
    "exp_009b",
    "exp_010a",
    "exp_010b",
    "exp_014",
]


def check_raw_data_ready(raw_dir: Path) -> bool:
    sample_sub = raw_dir / "sample_submission.csv"
    member_07 = raw_dir / "train" / "1.회원정보" / "201807_train_회원정보.parquet"
    return sample_sub.exists() and member_07.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="DACON 236460 GPU-First v2 파이프라인 통합 실행기")
    parser.add_argument("--milestone1", action="store_true", help="1차 마일스톤(fg_003 + GPU GBDT + VIP v2 + 앙상블)만 우선 실행")
    parser.add_argument("--force-rerun", action="store_true", help="이미 OOF가 존재하는 실험도 재실행")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])

    print("=" * 92)
    print("DACON 236460 GPU-First 고사양 파이프라인 v2 시작")
    print(f"Hardware: {get_hardware_summary()}")
    print("=" * 92)

    if not check_raw_data_ready(raw_dir):
        print(f"[ERROR] 원본 데이터가 아직 배치되지 않았습니다: {raw_dir}")
        print("        data/raw/에 데이콘 원본 데이터(train/, test/, sample_submission.csv)를 압축 해제한 뒤 다시 실행해 주세요.")
        return 1

    # 1. 고정 5-Fold 생성
    if not (proc_dir / "folds.parquet").exists():
        print("\n[Step 1/5] 고객 ID 단위 고정 5-Fold 생성...")
        create_fixed_folds()
    else:
        print("\n[Step 1/5] 기존 folds.parquet 재사용 (Zero Leakage 고정 분할)")

    # 2. 기본 고객 집계 피처셋 생성
    if not (proc_dir / "train_base.parquet").exists() or not (proc_dir / "test_base.parquet").exists():
        print("\n[Step 2/5] 기본 8대 도메인 고객 피처셋(train_base / test_base) 구축...")
        build_base_datasets()
    else:
        print("\n[Step 2/5] 기존 train_base / test_base 재사용")

    # 3. fg_001 + fg_002 파생변수 생성
    if not (proc_dir / "train_fg001_time.parquet").exists() or not (proc_dir / "train_fg002_ratio.parquet").exists():
        print("\n[Step 3/5] fg_001(6M 시계열) + fg_002(도메인 교차 비율) 구축...")
        build_all_engineered_features()
    else:
        print("\n[Step 3/5] 기존 fg_001 / fg_002 재사용")

    # 4. fg_003 (VIP A/B 분리 비율 + 6M 궤적 형상 + 채널/마케팅) 생성
    if not (proc_dir / "train_fg003_vip_traj.parquet").exists() or not (proc_dir / "test_fg003_vip_traj.parquet").exists():
        print("\n[Step 4/5] fg_003(VIP A/B 여신·이자수익 + 6M 궤적 형상 + 채널/마케팅) 구축...")
        build_fg003_features()
    else:
        print("\n[Step 4/5] 기존 fg_003 재사용")

    # 5. 모델 순차 학습 + 최종 그랜드 앙상블 v2
    exps = MILESTONE1_EXPS if args.milestone1 else V2_PIPELINE_EXPS
    print(f"\n[Step 5/5] 모델 학습 대상 ({len(exps)}개): {exps}")
    for eid in exps:
        if not args.force_rerun and (oof_dir / f"{eid}_oof.npy").exists() and (oof_dir / f"{eid}_test.npy").exists():
            print(f"  -> [SKIP] {eid} OOF/Test 이미 존재")
            continue
        print(f"\n{'-' * 80}\n[RUN] {eid} 시작\n{'-' * 80}")
        run_single_experiment(eid)

    print(f"\n{'=' * 92}\n[FINAL] exp_015 Grand Ensemble v2 + 제출 검증 실행\n{'=' * 92}")
    run_grand_ensemble_v2()

    # 최종 요약 테이블 출력
    print("\n" + "=" * 96)
    print(f"전체 파이프라인 완료! 총 소요 시간: {(time.time() - t0)/60:.1f}분")
    print("=" * 96)
    for eid in exps + ["exp_015"]:
        sp = art_dir / eid / "metrics_summary.json"
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            ll = s.get("oof_logloss", float("nan"))
            nf1 = s.get("nested_macro_f1", float("nan"))
            cf1 = s.get("nested_class_f1", {})
            c_str = "/".join(f"{cf1.get(k, 0.0):.4f}" for k in ("A", "B", "C", "D", "E"))
            print(f"  {eid:<10} | LogLoss={ll:.5f} | Nested Macro F1={nf1:.5f} | A/B/C/D/E=({c_str})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
