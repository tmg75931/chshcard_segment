"""표준 실험 오케스트레이터 CLI (기존 exp_001~006 + GPU-First 고도화 exp_008a~014 및 일괄 실행 지원)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.catboost_trainer import train_catboost_cv
from src.models.lgbm_trainer import train_lgbm_cv
from src.models.monthly_panel_trainer import train_monthly_panel_xgb_cv
from src.models.nn_sequence_trainer import train_deep_nn_cv
from src.models.ordinal_trainer import train_ordinal_xgb_cv
from src.models.vip_specialist import train_vip_specialist_cv, train_vip_specialist_v2_cv
from src.models.xgb_trainer import train_xgb_cv
from src.utils.config import load_config, resolve_path
from src.utils.hardware import get_hardware_summary

ALL_EXPS = [
    "scout_v2",
    "scout_v3",
    "exp_001",
    "exp_002",
    "exp_003",
    "exp_004",
    "exp_005",
    "exp_006",
    "exp_008a",
    "exp_008b",
    "exp_009a",
    "exp_009b",
    "exp_010a",
    "exp_010b",
    "exp_011",
    "exp_012",
    "exp_013",
    "exp_014",
    "exp_019a",
    "exp_019b",
    "exp_019c",
    "exp_020a",
    "exp_020b",
    "exp_021a",
    "exp_021b",
]

V2_PIPELINE_EXPS = [
    "scout_v2",
    "exp_009a",
    "exp_009b",
    "exp_010a",
    "exp_010b",
    "exp_008a",
    "exp_008b",
    "exp_011",
    "exp_012",
    "exp_013",
    "exp_014",
]


def run_single_experiment(exp_name: str) -> dict:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])

    with (proc_dir / "base_feature_meta.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    cat_cols = base_meta.get("categorical_cols", [])
    n_base = int(base_meta.get("n_features", 2060))

    tr_base = proc_dir / "train_base.parquet"
    te_base = proc_dir / "test_base.parquet"
    tr_fg1 = proc_dir / "train_fg001_time.parquet"
    te_fg1 = proc_dir / "test_fg001_time.parquet"
    tr_fg2 = proc_dir / "train_fg002_ratio.parquet"
    te_fg2 = proc_dir / "test_fg002_ratio.parquet"
    tr_fg3 = proc_dir / "train_fg003_vip_traj.parquet"
    te_fg3 = proc_dir / "test_fg003_vip_traj.parquet"
    tr_fg5 = proc_dir / "train_fg005_forensics_wide.parquet"
    te_fg5 = proc_dir / "test_fg005_forensics_wide.parquet"

    v2_tr_paths = [p for p in (tr_base, tr_fg1, tr_fg2, tr_fg3) if p.exists()]
    v2_te_paths = [p for p in (te_base, te_fg1, te_fg2, te_fg3) if p.exists()]
    v3_tr_paths = [p for p in (tr_base, tr_fg1, tr_fg2, tr_fg3, tr_fg5) if p.exists()]
    v3_te_paths = [p for p in (te_base, te_fg1, te_fg2, te_fg3, te_fg5) if p.exists()]
    ref_exp_for_v2 = next(
        (e for e in ("exp_008a", "scout_v2", "exp_009a", "exp_003") if (art_root / e / "fold0_gains.npy").exists()),
        None,
    )
    ref_exp_for_v3 = next(
        (e for e in ("exp_021a", "scout_v3", "exp_008a", "scout_v2") if (art_root / e / "fold0_gains.npy").exists()),
        None,
    )

    if exp_name == "scout_v3":
        # 초고속 5-Fold 무누수 피처 중요도 Scout v3 (fg_005 포함 전체 ~4,202 피처 대상, ~3분 소요)
        return train_lgbm_cv(
            exp_id="scout_v3",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            cat_cols_for_te=None,
            lgb_params={
                "learning_rate": 0.10,
                "max_bin": 127,
                "num_leaves": 63,
                "max_depth": 8,
                "min_child_samples": 15,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.20,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
            num_boost_round=280,
            early_stopping_rounds=40,
            seeds=(42,),
            add_tail_axes=False,
            add_peer_manifold=False,
        )

    if exp_name == "scout_v2":
        # 초고속 5-Fold 무누수 피처 중요도 Scout (전체 3,707 피처 대상, ~3분 소요)
        return train_lgbm_cv(
            exp_id="scout_v2",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            cat_cols_for_te=None,
            lgb_params={
                "learning_rate": 0.10,
                "max_bin": 127,
                "num_leaves": 63,
                "max_depth": 8,
                "min_child_samples": 15,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.20,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
            num_boost_round=260,
            early_stopping_rounds=40,
            seeds=(42,),
            add_tail_axes=False,
        )

    if exp_name == "exp_001":
        return train_lgbm_cv(
            exp_id="exp_001",
            train_paths=[tr_base],
            test_paths=[te_base],
            cat_cols_for_te=None,
            lgb_params={"learning_rate": 0.055, "max_delta_step": 2.0, "colsample_bytree": 0.35, "max_bin": 127},
            num_boost_round=1400,
            early_stopping_rounds=75,
        )

    if exp_name == "exp_002":
        return train_lgbm_cv(
            exp_id="exp_002",
            train_paths=[tr_base, tr_fg1],
            test_paths=[te_base, te_fg1],
            cat_cols_for_te=None,
            ref_base_exp_id="exp_001",
            n_base_cols_count=n_base,
            top_k_base_features=480,
            lgb_params={"learning_rate": 0.08, "max_delta_step": 0.0, "max_bin": 127, "colsample_bytree": 0.42},
            num_boost_round=950,
            early_stopping_rounds=60,
        )

    if exp_name == "exp_003":
        return train_lgbm_cv(
            exp_id="exp_003",
            train_paths=[tr_base, tr_fg1, tr_fg2],
            test_paths=[te_base, te_fg1, te_fg2],
            cat_cols_for_te=cat_cols,
            ref_base_exp_id="exp_001",
            n_base_cols_count=n_base,
            top_k_base_features=480,
            lgb_params={"learning_rate": 0.075, "max_delta_step": 0.0, "max_bin": 127, "colsample_bytree": 0.38},
            num_boost_round=1050,
            early_stopping_rounds=65,
        )

    if exp_name == "exp_004":
        return train_vip_specialist_cv(
            exp_id="exp_004",
            train_paths=[tr_base, tr_fg1, tr_fg2],
            test_paths=[te_base, te_fg1, te_fg2],
            base_global_exp_id="exp_003",
            ref_lgbm_exp_id="exp_003",
            top_k_features=650,
            cat_cols_for_te=cat_cols,
            vip_blend_alpha=0.65,
        )

    if exp_name == "exp_005":
        return train_xgb_cv(
            exp_id="exp_005",
            train_paths=[tr_base, tr_fg1, tr_fg2],
            test_paths=[te_base, te_fg1, te_fg2],
            ref_lgbm_exp_id="exp_003",
            top_k_features=420,
            cat_cols_for_te=cat_cols,
            xgb_params={"learning_rate": 0.08, "max_delta_step": 3.0},
            num_boost_round=950,
            early_stopping_rounds=60,
            add_tail_axes=False,
        )

    if exp_name == "exp_006":
        return train_catboost_cv(
            exp_id="exp_006",
            train_paths=[tr_base, tr_fg1, tr_fg2],
            test_paths=[te_base, te_fg1, te_fg2],
            ref_lgbm_exp_id="exp_003",
            top_k_features=340,
            cat_cols_for_te=cat_cols,
            cb_params={"iterations": 1150, "learning_rate": 0.085, "early_stopping_rounds": 65},
            add_tail_axes=False,
        )

    # ===================== GPU-First & High-Spec v2 Experiments =====================
    if exp_name == "exp_008a":
        # High-Capacity LightGBM (20T CPU, Fold내부 상위 850 피처 + Stratified TE + Tail Axes)
        return train_lgbm_cv(
            exp_id="exp_008a",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            cat_cols_for_te=cat_cols,
            ref_base_exp_id=ref_exp_for_v2,
            top_k_total_features=850,
            lgb_params={
                "learning_rate": 0.045,
                "max_bin": 255,
                "num_leaves": 63,
                "max_depth": 8,
                "min_child_samples": 12,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.30,
                "reg_alpha": 1.5,
                "reg_lambda": 6.0,
            },
            num_boost_round=2500,
            early_stopping_rounds=90,
            seeds=(42, 2026),
            add_tail_axes=True,
        )

    if exp_name == "exp_008b":
        # LightGBM ExtraTrees 변형 (무작위 임계값 분할로 극소수 A·B 과적합 억제 및 분산 감소)
        return train_lgbm_cv(
            exp_id="exp_008b",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            cat_cols_for_te=cat_cols,
            ref_base_exp_id=ref_exp_for_v2,
            top_k_total_features=850,
            lgb_params={
                "extra_trees": True,
                "learning_rate": 0.05,
                "max_bin": 255,
                "num_leaves": 79,
                "max_depth": 9,
                "min_child_samples": 10,
                "max_delta_step": 2.0,
                "subsample": 0.82,
                "colsample_bytree": 0.32,
                "reg_alpha": 1.2,
                "reg_lambda": 5.0,
            },
            num_boost_round=2500,
            early_stopping_rounds=90,
            seeds=(42,),
            add_tail_axes=True,
        )

    if exp_name == "exp_009a":
        # RTX 4060 GPU XGBoost High-Capacity (상위 750 + Stratified TE + Tail, QuantileDMatrix)
        return train_xgb_cv(
            exp_id="exp_009a",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=750,
            cat_cols_for_te=cat_cols,
            xgb_params={
                "learning_rate": 0.055,
                "max_bin": 128,
                "max_depth": 7,
                "min_child_weight": 0.05,
                "max_delta_step": 2.5,
                "subsample": 0.80,
                "colsample_bytree": 0.35,
                "reg_alpha": 1.5,
                "reg_lambda": 6.0,
            },
            num_boost_round=2400,
            early_stopping_rounds=100,
            seeds=(42,),
            sample_weight_power=0.0,
            add_tail_axes=True,
            use_gpu=True,
        )

    if exp_name == "exp_009b":
        # RTX 4060 GPU Mild Cost-Sensitive XGBoost (A·B 분할 예산 확장 + Bayes Prior-Odds 역보정)
        return train_xgb_cv(
            exp_id="exp_009b",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=650,
            cat_cols_for_te=cat_cols,
            xgb_params={
                "learning_rate": 0.055,
                "max_bin": 128,
                "max_depth": 6,
                "min_child_weight": 0.10,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.35,
                "reg_alpha": 2.0,
                "reg_lambda": 8.0,
            },
            num_boost_round=2200,
            early_stopping_rounds=90,
            seeds=(42,),
            sample_weight_power=0.30,
            add_tail_axes=True,
            use_gpu=True,
        )

    if exp_name == "exp_010a":
        # RTX 4060 GPU CatBoost SymmetricTree (depth=6, 4000 iter, Native Categoricals + Stratified TE)
        return train_catboost_cv(
            exp_id="exp_010a",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=650,
            cat_cols_for_te=cat_cols,
            native_cat_cols=cat_cols,
            cb_params={
                "iterations": 4000,
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 6.0,
                "border_count": 128,
                "early_stopping_rounds": 120,
            },
            seeds=(42,),
            add_tail_axes=True,
            use_gpu=True,
        )

    if exp_name == "exp_010b":
        # RTX 4060 GPU CatBoost Lossguide (비대칭 리프 성장으로 대칭 트리 대비 높은 다양성)
        return train_catboost_cv(
            exp_id="exp_010b",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=650,
            cat_cols_for_te=cat_cols,
            native_cat_cols=cat_cols,
            cb_params={
                "grow_policy": "Lossguide",
                "max_leaves": 48,
                "depth": 8,
                "iterations": 3200,
                "learning_rate": 0.045,
                "l2_leaf_reg": 8.0,
                "border_count": 128,
                "early_stopping_rounds": 110,
            },
            seeds=(42,),
            add_tail_axes=True,
            use_gpu=True,
        )

    if exp_name == "exp_011":
        # 240만 행 월별 패널 GPU XGBoost (접근법 B: Zero Group Leakage + 6M 확률 궤적 메타 피처)
        return train_monthly_panel_xgb_cv(
            exp_id="exp_011",
            xgb_params={"learning_rate": 0.055, "max_bin": 128, "max_depth": 7},
            num_boost_round=1800,
            early_stopping_rounds=80,
            use_gpu=True,
        )

    if exp_name == "exp_012":
        # PyTorch bf16 Dual-Branch 6M Sequence (Conv1d+BiGRU+Attention) + PLR-ResNet
        return train_deep_nn_cv(
            exp_id="exp_012",
            arch="seq_plr_resnet",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=380,
            cat_cols=cat_cols,
            epochs=20,
            batch_size=1024,
            lr=1.5e-3,
            weight_decay=1e-2,
            logit_adj_tau=0.0,
            seeds=(42,),
        )

    if exp_name == "exp_013":
        # PyTorch bf16 TabM (BatchEnsemble k=16) + Mild Logit Adjustment (tau=0.35)
        return train_deep_nn_cv(
            exp_id="exp_013",
            arch="tabm",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v2,
            top_k_features=420,
            cat_cols=cat_cols,
            epochs=22,
            batch_size=1024,
            lr=1.8e-3,
            weight_decay=1e-2,
            logit_adj_tau=0.35,
            seeds=(42,),
        )

    if exp_name == "exp_014":
        # VIP-Native 피처 선택 + 10-Seed 배깅 VIP 스페셜리스트 v2 (3-Class + RareBin + Direct A-vs-B)
        oof_dir = resolve_path(cfg["paths"]["oof_dir"])
        base_g = next(
            (e for e in ("exp_009a", "exp_008a", "exp_010a", "exp_003") if (oof_dir / f"{e}_oof.npy").exists()),
            "exp_008a",
        )
        return train_vip_specialist_v2_cv(
            exp_id="exp_014",
            train_paths=v2_tr_paths,
            test_paths=v2_te_paths,
            base_global_exp_id=base_g,
            top_k_vip_features=450,
            cat_cols_for_te=cat_cols,
            vip_blend_alpha=0.65,
            use_gpu=True,
        )

    if exp_name == "exp_019a":
        # CatBoost GPU Symmetric v3 완전 수렴 (9,000 iter, lr=0.03, 2-Seed, NativeCat + fg_005 + Peer/Manifold)
        return train_catboost_cv(
            exp_id="exp_019a",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v3,
            top_k_features=1150,
            cat_cols_for_te=None,
            native_cat_cols=cat_cols,
            cb_params={
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "iterations": 9000,
                "learning_rate": 0.03,
                "depth": 6,
                "l2_leaf_reg": 6.0,
                "random_strength": 1.0,
                "border_count": 128,
                "early_stopping_rounds": 220,
                "verbose": 500,
            },
            seeds=(42, 2024),
            add_tail_axes=True,
            add_peer_manifold=True,
            use_gpu=True,
        )

    if exp_name == "exp_019b":
        # CatBoost GPU Lossguide v3 완전 수렴 (7,500 iter, max_leaves=48, NativeCat + fg_005 + Peer/Manifold)
        return train_catboost_cv(
            exp_id="exp_019b",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v3,
            top_k_features=1100,
            cat_cols_for_te=None,
            native_cat_cols=cat_cols,
            cb_params={
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "grow_policy": "Lossguide",
                "max_leaves": 48,
                "iterations": 7500,
                "learning_rate": 0.03,
                "depth": 8,
                "l2_leaf_reg": 10.0,
                "random_strength": 1.2,
                "border_count": 128,
                "early_stopping_rounds": 200,
                "verbose": 500,
            },
            seeds=(42,),
            add_tail_axes=True,
            add_peer_manifold=True,
            use_gpu=True,
        )

    if exp_name == "exp_019c":
        # CatBoost GPU MultiClassOneVsAll (5개 클래스 독립 이진 마진 — Softmax 경쟁 제거로 A/B 다양성 극대화)
        return train_catboost_cv(
            exp_id="exp_019c",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v3,
            top_k_features=1050,
            cat_cols_for_te=None,
            native_cat_cols=cat_cols,
            cb_params={
                "loss_function": "MultiClassOneVsAll",
                "eval_metric": "MultiClassOneVsAll",
                "iterations": 6500,
                "learning_rate": 0.035,
                "depth": 6,
                "l2_leaf_reg": 7.0,
                "random_strength": 1.0,
                "border_count": 128,
                "early_stopping_rounds": 200,
                "verbose": 500,
            },
            seeds=(42,),
            add_tail_axes=True,
            add_peer_manifold=True,
            use_gpu=True,
        )

    if exp_name == "exp_020a":
        # XGBoost GPU Full v3 (4,500 iter, lr=0.025, 2-Seed, top_k=1050 + fg_005 + Peer/Manifold)
        return train_xgb_cv(
            exp_id="exp_020a",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v3,
            top_k_features=1050,
            cat_cols_for_te=cat_cols,
            xgb_params={
                "learning_rate": 0.025,
                "max_depth": 7,
                "min_child_weight": 0.05,
                "max_delta_step": 2.5,
                "subsample": 0.80,
                "colsample_bytree": 0.30,
                "reg_alpha": 1.5,
                "reg_lambda": 6.0,
            },
            num_boost_round=4500,
            early_stopping_rounds=140,
            seeds=(42, 2024),
            add_tail_axes=True,
            add_peer_manifold=True,
            use_gpu=True,
        )

    if exp_name == "exp_020b":
        # Ordinal Cumulative GPU XGBoost (E<D<C<B<A 서열 누적 이진 분류기 4종)
        return train_ordinal_xgb_cv(
            exp_id="exp_020b",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_lgbm_exp_id=ref_exp_for_v3,
            top_k_features=950,
            cat_cols_for_te=cat_cols,
            add_tail_axes=True,
            add_peer_manifold=True,
            use_gpu=True,
        )

    if exp_name == "exp_021a":
        # LightGBM v3 GBDT Full (4,500 iter, lr=0.025, 2-Seed, top_k=1050 + fg_005 + Peer/Manifold)
        return train_lgbm_cv(
            exp_id="exp_021a",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_base_exp_id=ref_exp_for_v3,
            top_k_total_features=1050,
            cat_cols_for_te=cat_cols,
            lgb_params={
                "learning_rate": 0.025,
                "max_bin": 255,
                "num_leaves": 63,
                "max_depth": 8,
                "min_child_samples": 12,
                "max_delta_step": 2.0,
                "subsample": 0.80,
                "colsample_bytree": 0.25,
                "reg_alpha": 1.5,
                "reg_lambda": 6.0,
            },
            num_boost_round=4500,
            early_stopping_rounds=140,
            seeds=(42, 2024),
            add_tail_axes=True,
            add_peer_manifold=True,
        )

    if exp_name == "exp_021b":
        # LightGBM v3 ExtraTrees Full (5,500 iter — 기존 2500 cap 완전 해제 + fg_005 + Peer/Manifold)
        return train_lgbm_cv(
            exp_id="exp_021b",
            train_paths=v3_tr_paths,
            test_paths=v3_te_paths,
            ref_base_exp_id=ref_exp_for_v3,
            top_k_total_features=1050,
            cat_cols_for_te=cat_cols,
            lgb_params={
                "extra_trees": True,
                "learning_rate": 0.03,
                "max_bin": 255,
                "num_leaves": 95,
                "max_depth": 9,
                "min_child_samples": 10,
                "max_delta_step": 2.5,
                "subsample": 0.85,
                "colsample_bytree": 0.30,
                "reg_alpha": 2.0,
                "reg_lambda": 8.0,
            },
            num_boost_round=5500,
            early_stopping_rounds=160,
            seeds=(42,),
            add_tail_axes=True,
            add_peer_manifold=True,
        )

    raise ValueError(f"알 수 없는 실험 ID: {exp_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exp", choices=ALL_EXPS)
    group.add_argument("--run-all-v2", action="store_true", help="GPU-First v2 전체 실험(exp_008a~014) 순차 실행")
    parser.add_argument("--skip-existing", action="store_true", help="이미 OOF 파일이 있는 실험 건너뛰기")
    args = parser.parse_args()

    print(f"[Hardware] {get_hardware_summary()}")
    cfg = load_config()
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])

    targets = V2_PIPELINE_EXPS if args.run_all_v2 else [args.exp]
    for exp_id in targets:
        if args.skip_existing and (oof_dir / f"{exp_id}_oof.npy").exists():
            print(f"[SKIP] {exp_id} OOF 이미 존재: {oof_dir / f'{exp_id}_oof.npy'}")
            continue
        run_single_experiment(exp_id)


if __name__ == "__main__":
    main()
