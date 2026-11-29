"""하네스 파이프라인 무결성, 누수 방지 및 GPU 모델 스모크 단위 테스트 스위트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from src.data.cleaners import clean_domain_lazy_or_df, parse_ordinal_string_value
from src.evaluation.metrics import (
    evaluate_predictions,
    evaluate_probabilities,
    paired_bootstrap_macro_f1,
)
from src.evaluation.postprocess import (
    _fast_macro_f1_over_candidates,
    apply_multipliers,
    apply_temperature_scaling,
    fit_temperature_scaling,
    nested_oof_postprocess,
)
from src.features.vip_and_trajectory import compute_fold_tail_axis_features
from src.models.lgbm_trainer import fit_fold_smoothed_target_encoding
from src.models.monthly_panel_trainer import (
    aggregate_monthly_probs_to_customer,
    map_customer_folds_to_panel,
)
from src.models.vip_specialist import select_vip_native_features
from src.utils.config import PROJECT_ROOT
from src.utils.hardware import cleanup_gpu, detect_torch_cuda, has_cuda_gpu


def test_ordinal_and_sentinel_cleaning() -> None:
    assert parse_ordinal_string_value("연령", "40대") == 40.0
    assert parse_ordinal_string_value("연령", "70대이상") == 70.0
    assert parse_ordinal_string_value("이용금액대", "01.100만원+") == 100.0
    assert parse_ordinal_string_value("이용금액대", "09.미사용") == 0.0
    assert parse_ordinal_string_value("할인건수_R3M", "20회 이상") == 20.0
    assert parse_ordinal_string_value("할인건수_R3M", None) is None

    df = pl.DataFrame(
        {
            "ID": ["C1", "C2", "C3"],
            "기준년월": [201807, 201807, 201807],
            "연체일수_최근": [-999999, 0, 15],
            "rv최초시작후경과일": [99999999, 120, 365],
            "상수컬럼": [1, 1, 1],
            "거주시도명": ["서울", "경기", None],
        }
    )
    cleaned, num_cols, nom_cols = clean_domain_lazy_or_df(
        df,
        constant_cols=["상수컬럼"],
        nominal_vocab={"거주시도명": ["경기", "서울"]},
    )
    assert "상수컬럼" not in cleaned.columns
    assert cleaned["연체일수_최근"].to_list() == [None, 0.0, 15.0]
    assert cleaned["rv최초시작후경과일"].to_list() == [None, 120.0, 365.0]
    assert cleaned["거주시도명"].to_list() == [1, 0, -1]
    assert set(num_cols) == {"연체일수_최근", "rv최초시작후경과일"}
    assert nom_cols == ["거주시도명"]


def test_nested_postprocess_improves_or_preserves_imbalanced() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.02, 0.01, 0.07, 0.15, 0.75])
    folds = np.arange(n) % 5

    logits = rng.normal(0, 0.8, size=(n, 5))
    for i in range(n):
        logits[i, y[i]] += 1.8
    logits[:, 4] += 1.2
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)

    res = nested_oof_postprocess(probs, y, folds, n_rounds=3)
    assert res["nested_metrics"]["macro_f1"] >= res["raw_metrics"]["macro_f1"]
    preds = apply_multipliers(probs, res["consensus_weights"])
    assert preds.shape == (n,)
    assert set(np.unique(preds)).issubset({0, 1, 2, 3, 4})


def test_fast_macro_f1_matches_sklearn_exact() -> None:
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(123)
    n = 600
    y_true = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.02, 0.01, 0.08, 0.19, 0.70]).astype(np.int32)
    probs = rng.dirichlet(np.ones(5), size=n)
    k = 1
    other_cols = [0, 2, 3, 4]
    other_max_idx = np.argmax(probs[:, other_cols], axis=1)
    other_max_val = probs[np.arange(n), np.array(other_cols)[other_max_idx]]
    other_best_cls = np.array(other_cols, dtype=np.int32)[other_max_idx]
    cands = np.geomspace(0.1, 20.0, 25)

    fast_scores = _fast_macro_f1_over_candidates(
        y_true, other_best_cls, other_max_val, probs[:, k], k, cands, n_classes=5
    )
    ref_scores = np.array(
        [
            f1_score(
                y_true,
                np.where(w * probs[:, k] > other_max_val, k, other_best_cls),
                labels=[0, 1, 2, 3, 4],
                average="macro",
                zero_division=0,
            )
            for w in cands
        ]
    )
    assert np.allclose(fast_scores, ref_scores, atol=1e-12)


def test_stratified_inner_te_zero_leakage() -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.integers(-1, 6, size=(500, 3)).astype(np.float32)
    y_tr = np.array([1] * 10 + [0] * 25 + [2] * 65 + [3] * 100 + [4] * 300, dtype=np.int32)
    rng.shuffle(y_tr)
    x_va = rng.integers(-1, 6, size=(120, 3)).astype(np.float32)
    x_te = rng.integers(-1, 6, size=(80, 3)).astype(np.float32)

    tr_e1, va_e1, te_e1 = fit_fold_smoothed_target_encoding(x_tr, y_tr, x_va, x_te, seed=42)
    assert tr_e1.shape == (500, 12)
    assert va_e1.shape == (120, 12)
    assert te_e1.shape == (80, 12)
    assert np.isfinite(tr_e1).all() and np.isfinite(va_e1).all() and np.isfinite(te_e1).all()

    # 검증/테스트 입력값을 바꿔도 train 인코딩이 절대 변하지 않음을 확인 (Zero Leakage)
    x_va_mut = np.full_like(x_va, 5.0)
    tr_e2, _, _ = fit_fold_smoothed_target_encoding(x_tr, y_tr, x_va_mut, x_te, seed=42)
    assert np.allclose(tr_e1, tr_e2, atol=1e-7)


def test_temperature_scaling_reduces_miscalibrated_nll() -> None:
    rng = np.random.default_rng(99)
    n = 1500
    y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.02, 0.01, 0.07, 0.15, 0.75])
    true_logits = rng.normal(0, 1.0, size=(n, 5))
    for i in range(n):
        true_logits[i, y[i]] += 2.0
    # 심각한 과신(over-confident, 3.5배 팽창) 확률 생성
    over_logits = true_logits * 3.5
    over_logits -= over_logits.max(axis=1, keepdims=True)
    probs_over = np.exp(over_logits)
    probs_over /= probs_over.sum(axis=1, keepdims=True)

    ll_before = evaluate_probabilities(y, probs_over)["oof_logloss"]
    t_opt = fit_temperature_scaling(probs_over, y, per_class=False)
    probs_cal = apply_temperature_scaling(probs_over, float(t_opt[0]))
    ll_after = evaluate_probabilities(y, probs_cal)["oof_logloss"]
    assert float(t_opt[0]) > 1.5
    assert ll_after < ll_before


def test_vip_native_feature_selector_finds_rare_signal() -> None:
    rng = np.random.default_rng(11)
    n = 600
    y = np.array([0] * 30 + [1] * 12 + [2] * (n - 42), dtype=np.int32)
    x = rng.normal(0, 1, size=(n, 50)).astype(np.float32)
    # 피처 7번은 B 전용 강력 시그널, 피처 19번은 A 전용 강력 시그널
    x[y == 1, 7] += 4.5
    x[y == 0, 19] += 4.0

    sel = select_vip_native_features(x, y, top_k=15, seed=42)
    assert len(sel) == 15
    assert 7 in sel and 19 in sel


def test_monthly_panel_group_isolation_and_aggregation() -> None:
    cust_folds = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int32)
    panel_folds = map_customer_folds_to_panel(cust_folds, n_months=6)
    assert len(panel_folds) == 60
    # 동일 고객의 6개월 관측치가 모두 정확히 같은 Fold에 속하는지 검증
    reshaped = panel_folds.reshape(6, 10)
    for c_idx in range(10):
        assert len(set(reshaped[:, c_idx].tolist())) == 1

    rng = np.random.default_rng(21)
    raw_p = rng.dirichlet(np.ones(5), size=60).astype(np.float32)
    cust_p, meta = aggregate_monthly_probs_to_customer(raw_p, n_customers=10, n_months=6)
    assert cust_p.shape == (10, 5)
    assert meta.shape == (10, 25)
    assert np.allclose(cust_p.sum(axis=1), 1.0, atol=1e-5)


def test_fold_tail_axes_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(5)
    feat_names = [
        "정상청구원금_B0M__mean6",
        "평잔_6M__mean6",
        "rat_이자성여신잔액합계__mean6",
        "rat_한도대비총잔액비율__mean6",
    ]
    x_tr = np.abs(rng.normal(100, 30, size=(300, 4))).astype(np.float32)
    x_va = np.abs(rng.normal(100, 30, size=(80, 4))).astype(np.float32)
    x_te = np.abs(rng.normal(100, 30, size=(50, 4))).astype(np.float32)
    t_tr, t_va, t_te, names = compute_fold_tail_axis_features(x_tr, x_va, x_te, feat_names)
    assert t_tr.shape == (300, 5) and t_va.shape == (80, 5) and t_te.shape == (50, 5)
    assert len(names) == 5
    assert np.isfinite(t_tr).all() and np.isfinite(t_va).all()

    y = np.array([0] * 10 + [1] * 6 + [2] * 30 + [3] * 60 + [4] * 200, dtype=np.int32)
    pred_good = y.copy()
    pred_bad = np.full_like(y, 4)
    boot = paired_bootstrap_macro_f1(y, pred_good, pred_bad, n_boot=100, seed=42)
    assert boot["p_new_better"] == 1.0
    assert boot["mean_diff"] > 0.5


def test_gpu_stack_smoke_synthetic() -> None:
    """RTX 4060 CUDA 환경에서 XGBoost QuantileDMatrix, CatBoost GPU+NativeCat, PyTorch bf16 NN/TabM 동작 검증."""
    import torch
    import xgboost as xgb
    from catboost import CatBoostClassifier

    from src.models.catboost_trainer import _build_catboost_pool
    from src.models.nn_sequence_trainer import DualBranchSeqPLRResNet, TabMClassifier

    rng = np.random.default_rng(42)
    x_num = rng.normal(0, 1, size=(256, 20)).astype(np.float32)
    x_cat = rng.integers(0, 5, size=(256, 3)).astype(np.int32)
    y = rng.integers(0, 5, size=256).astype(np.int32)

    gpu_ready = has_cuda_gpu()

    # 1) XGBoost QuantileDMatrix (GPU 우선)
    dtr = xgb.QuantileDMatrix(x_num, label=y, max_bin=64)
    bst = xgb.train(
        {
            "objective": "multi:softprob",
            "num_class": 5,
            "tree_method": "hist",
            "device": "cuda" if gpu_ready else "cpu",
            "max_bin": 64,
            "max_depth": 4,
            "verbosity": 0,
        },
        dtr,
        num_boost_round=5,
    )
    p_xgb = bst.predict(dtr)
    assert p_xgb.shape == (256, 5) and np.allclose(p_xgb.sum(axis=1), 1.0, atol=1e-5)

    # 2) CatBoost GPU + Native Categoricals
    pool = _build_catboost_pool(x_num, x_cat, y=y)
    cb = CatBoostClassifier(
        loss_function="MultiClass",
        task_type="GPU" if gpu_ready else "CPU",
        iterations=10,
        depth=4,
        verbose=False,
        allow_writing_files=False,
    )
    cb.fit(pool)
    p_cb = cb.predict_proba(pool)
    assert p_cb.shape == (256, 5) and np.allclose(p_cb.sum(axis=1), 1.0, atol=1e-5)

    # 3) PyTorch bf16 DualBranchSeqPLRResNet & TabMClassifier
    c_info = detect_torch_cuda()
    dev = torch.device("cuda" if c_info["available"] else "cpu")
    amp_dt = torch.bfloat16 if c_info["bf16_supported"] else torch.float16
    xt = torch.from_numpy(x_num[:32]).to(dev)
    xc = torch.from_numpy(x_cat[:32].astype(np.int64)).to(dev)
    xs = torch.randn(32, 6, 12, device=dev)
    yt = torch.from_numpy(y[:32].astype(np.int64)).to(dev)

    m_seq = DualBranchSeqPLRResNet(20, 12, [6, 6, 6], d_tab=64, d_seq=32).to(dev)
    m_tabm = TabMClassifier(20, [6, 6, 6], k=8, d_hidden=64).to(dev)
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(dev.type == "cuda")):
        out1 = m_seq(xt, xc, xs)
        out2 = m_tabm(xt, xc)
        loss = torch.nn.functional.cross_entropy(out1, yt) + torch.nn.functional.cross_entropy(
            out2.mean(dim=1), yt
        )
    loss.backward()
    assert out1.shape == (32, 5) and out2.shape == (32, 8, 5)
    cleanup_gpu()


def test_end_to_end_synthetic_parquet_fg003_panel_seq_vip(tmp_path) -> None:
    """임시 8대 도메인 × 6개월 합성 Parquet으로 fg_003, 월별 패널, 시퀀스 텐서, VIP 배깅 전 구간 통합 검증."""
    from src.features.vip_and_trajectory import build_fg003_for_split
    from src.models.monthly_panel_trainer import _build_monthly_panel_matrix
    from src.models.nn_sequence_trainer import _load_or_build_seq_tensor
    from src.models.vip_specialist import _fit_bagged_rare_binary, _fit_direct_ab_specialist

    rng = np.random.default_rng(2026)
    months = [201807, 201808, 201809, 201810, 201811, 201812]
    domains = {
        "1.회원정보": ("회원정보", ["이용금액_R3M_신용체크", "_1순위카드이용금액", "_2순위카드이용금액", "유효카드수_신용"]),
        "2.신용정보": ("신용정보", ["카드이용한도금액", "CA한도금액", "상향가능한도금액", "CA이자율_할인전", "CL이자율_할인전", "RV일시불이자율_할인전"]),
        "3.승인매출정보": ("승인매출정보", ["이용금액_일시불_B0M", "이용금액_할부_B0M", "이용금액_CA_B0M", "이용금액_카드론_B0M", "정상청구원금_B0M", "정상청구원금_B2M", "정상청구원금_B5M", "이용가맹점수"]),
        "4.청구입금정보": ("청구정보", ["청구금액_B0", "청구금액_R6M", "포인트_적립포인트_R12M", "마일_적립포인트_R12M", "혜택수혜금액_R3M"]),
        "5.잔액정보": ("잔액정보", ["잔액_일시불_B0M", "잔액_할부_B0M", "잔액_현금서비스_B0M", "잔액_리볼빙일시불이월_B0M", "잔액_카드론_B0M", "월중평잔", "평잔_6M"]),
        "6.채널정보": ("채널정보", ["방문횟수_앱_R6M", "인입횟수_ARS_R6M", "상담건수"]),
        "7.마케팅정보": ("마케팅정보", ["캠페인접촉건수_R12M", "캠페인반응건수"]),
        "8.성과정보": ("성과정보", ["잔액_신판평균한도소진율_r6m", "혜택수혜율_R3M"]),
    }

    for split_name, n_cust in (("train", 40), ("test", 15)):
        ids = [f"{split_name.upper()}_{i:04d}" for i in range(n_cust)]
        for dom, (sfx, cols) in domains.items():
            d_dir = tmp_path / split_name / dom
            d_dir.mkdir(parents=True, exist_ok=True)
            for m in months:
                data: dict[str, object] = {"ID": ids, "기준년월": [m] * n_cust}
                for c in cols:
                    if c in ("방문횟수_앱_R6M", "인입횟수_ARS_R6M", "캠페인접촉건수_R12M"):
                        data[c] = [f"{int(v)}회" for v in rng.integers(0, 15, size=n_cust)]
                    else:
                        data[c] = rng.uniform(0, 5000, size=n_cust).astype(np.float32)
                pl.DataFrame(data).write_parquet(d_dir / f"{m}_{split_name}_{sfx}.parquet")

    meta = {"constant_cols": {}, "nominal_vocab": {}}
    tr_fg3, tr_dyn = build_fg003_for_split(tmp_path / "train", months, meta, selected_dyn_map=None)
    te_fg3, _ = build_fg003_for_split(tmp_path / "test", months, meta, selected_dyn_map=tr_dyn)
    assert tr_fg3.columns == te_fg3.columns
    assert len(tr_fg3) == 40 and len(te_fg3) == 15
    tr_arr = tr_fg3.drop("ID").to_numpy()
    assert np.isfinite(tr_arr).all()
    assert any(c.startswith("vip_") for c in tr_fg3.columns)
    assert any(c.startswith("traj_") for c in tr_fg3.columns)
    assert any(c.startswith("ch_") for c in tr_fg3.columns)

    panel_tr, p_names, n_tr = _build_monthly_panel_matrix(tmp_path / "train", months, tmp_path / "panel_tr.dat")
    assert panel_tr.shape == (40 * 6, len(p_names)) and n_tr == 40
    assert any(c.endswith("__delta1m") for c in p_names)

    seq_tr = _load_or_build_seq_tensor(tmp_path / "train", months, tmp_path / "seq_tr.dat")
    assert seq_tr.shape[0] == 40 and seq_tr.shape[1] == 6 and seq_tr.shape[2] > 0

    # VIP Rare-Binary & Direct A-vs-B 배깅 스모크 검증
    x_v = rng.normal(0, 1, size=(120, 20)).astype(np.float32)
    y_bin = np.array([1] * 10 + [0] * 110, dtype=np.int32)
    x_v[:10, 0] += 3.0
    p_va, p_te = _fit_bagged_rare_binary(
        x_v, y_bin, x_v[:30], x_v[:20], seed=42, n_lgb_seeds=2, n_cb_seeds=1, n_xgb_seeds=1, use_gpu=has_cuda_gpu()
    )
    assert p_va.shape == (30,) and p_te.shape == (20,)
    assert np.all((p_va > 0.0) & (p_va < 1.0))

    p_ab_va, p_ab_te = _fit_direct_ab_specialist(x_v[:40], np.array([1] * 8 + [0] * 32, dtype=np.int32), x_v[:25], x_v[:15])
    assert p_ab_va.shape == (25,) and p_ab_te.shape == (15,)
    assert np.all((p_ab_va > 0.0) & (p_ab_va < 1.0))
    cleanup_gpu()


def test_folds_file_if_exists() -> None:
    folds_path = PROJECT_ROOT / "data" / "processed" / "folds.parquet"
    if folds_path.exists():
        df = pd.read_parquet(folds_path)
        assert len(df) == 400_000
        assert df["ID"].is_unique
        assert set(df["fold"].unique()) == {0, 1, 2, 3, 4}
        b_counts = df[df["Segment"] == "B"]["fold"].value_counts()
        assert len(b_counts) == 5
        assert b_counts.min() >= 4


def test_11m_billing_reconstruction_exact() -> None:
    from src.features.forensics_and_wide import reconstruct_11m_series_from_arrays

    # 11개월(201802..201812) 정답 시퀀스: 100, 200, ..., 1100
    true_11m = np.arange(1, 12, dtype=np.float32) * 100.0
    true_11m = np.vstack([true_11m, true_11m * 2.0])
    b5m = true_11m[:, 0:6].copy()  # 201802..201807
    b2m = true_11m[:, 3:9].copy()  # 201805..201810
    b0m = true_11m[:, 5:11].copy()  # 201807..201812
    # B0M이 최신 우선인지 검증하기 위해 201807 시점의 B5M을 일부러 9999로 오염
    b5m[:, 5] = 9999.0

    rec, rev_delta = reconstruct_11m_series_from_arrays(b5m, b2m, b0m)
    assert rec.shape == (2, 11)
    assert np.isfinite(rec).all()
    assert np.allclose(rec, true_11m, atol=1e-5)
    assert np.allclose(rev_delta, 9999.0 - b0m[:, 0], atol=1e-5)


def test_peer_and_manifold_zero_leakage() -> None:
    from src.features.forensics_and_wide import (
        MANIFOLD_CANDIDATE_COLS,
        PEER_TARGET_COLS,
        compute_fold_peer_and_manifold_features,
    )

    rng = np.random.default_rng(99)
    feat_names = ["이용금액대__last", "카드이용한도금액__mean6"] + PEER_TARGET_COLS + MANIFOLD_CANDIDATE_COLS
    # 중복 제거 순서 유지
    feat_names = list(dict.fromkeys(feat_names))
    n_tr, n_va, n_te = 300, 80, 40
    x_tr = rng.uniform(0, 1000, size=(n_tr, len(feat_names))).astype(np.float32)
    x_va_1 = rng.uniform(0, 1000, size=(n_va, len(feat_names))).astype(np.float32)
    x_va_2 = x_va_1.copy()
    x_va_2[:, 2:] = 999999.0  # Validation 극단 변조
    x_te = rng.uniform(0, 1000, size=(n_te, len(feat_names))).astype(np.float32)
    y_tr = np.array([0] * 10 + [1] * 5 + [2] * 35 + [3] * 80 + [4] * 170, dtype=np.int32)

    tr1, _, te1, names1 = compute_fold_peer_and_manifold_features(x_tr, y_tr, x_va_1, x_te, feat_names)
    tr2, _, te2, names2 = compute_fold_peer_and_manifold_features(x_tr, y_tr, x_va_2, x_te, feat_names)
    assert names1 == names2 and len(names1) > 0
    assert np.allclose(tr1, tr2, atol=1e-6)
    assert np.allclose(te1, te2, atol=1e-6)


def test_ordinal_cumulative_prob_simplex() -> None:
    from src.models.ordinal_trainer import cumulative_probs_to_multiclass

    # 일부러 비단조(non-monotonic) 역전 케이스 포함
    q = np.array(
        [
            [0.80, 0.50, 0.10, 0.02],
            [0.30, 0.60, 0.70, 0.90],
        ],
        dtype=np.float32,
    )
    p = cumulative_probs_to_multiclass(q)
    assert p.shape == (2, 5)
    assert np.all(p > 0.0)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_fold_isolated_pseudo_label_isolation() -> None:
    from scripts.run_pseudo_labeling import select_fold_isolated_pseudo_labels

    t1 = np.array([[0.01, 0.01, 0.01, 0.01, 0.96], [0.98, 0.01, 0.0, 0.0, 0.01], [0.01, 0.01, 0.97, 0.01, 0.0]], dtype=np.float32)
    t2 = np.array([[0.01, 0.01, 0.01, 0.01, 0.96], [0.97, 0.01, 0.01, 0.0, 0.01], [0.01, 0.01, 0.50, 0.48, 0.0]], dtype=np.float32)
    mask, labels = select_fold_isolated_pseudo_labels([t1, t2], conf_threshold=0.95, allowed_classes=(2, 3, 4))
    # 행 0: E(4) 일치 & >=0.95 -> 선택됨
    # 행 1: A(0)이므로 allowed_classes=(2,3,4)에서 제외됨
    # 행 2: 평균 확률 0.735 < 0.95 -> 제외됨
    assert mask.tolist() == [True, False, False]
    assert labels.tolist() == [4]
