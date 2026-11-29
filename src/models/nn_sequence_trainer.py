"""Phase 3B: RTX 4060 GPU `bf16` AMP 기반 테이블·6개월 시퀀스 딥러닝 학습기 (exp_012 & exp_013).

트리 계열(계단 함수 분할)과 구조적으로 직교하는 연속 표현(Smooth Decision Boundary) 기반 2종 신경망:
1. `seq_plr_resnet` (exp_012):
   - Branch 1: 고객별 6개월 핵심 원천 시퀀스 텐서 `(N, 6, C_seq)` -> Conv1d + 2-Layer BiGRU + Temporal Attention
   - Branch 2: 상위 정적/집계 피처 -> Periodic Numerical Embeddings (PLR, sin/cos 주파수) + 3-Block Pre-Norm ResNet
   - Categorical Embeddings 결합 + Fold 내부 무누수 Quantile/Robust 정규화
2. `tabm` (exp_013):
   - TabM (BatchEnsemble MLP, ICLR 2025 SOTA): 단일 GPU Forward Pass에서 k=16개의 독립 Rank-1 어댑터 앙상블 동시 학습
   - Logit Adjustment (Menon et al.) 옵션으로 극소수 A·B 표현 붕괴 방지 + 추론 시 원래 사전확률 복원
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from sklearn.preprocessing import QuantileTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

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
from src.features.domain_timeseries import KEY_TEMPORAL_COLS
from src.models.lgbm_trainer import load_feature_matrix
from src.models.xgb_trainer import _select_fold_feature_indices
from src.utils.config import get_process_memory_mb, load_config, resolve_path, set_seed
from src.utils.hardware import cleanup_gpu, detect_torch_cuda


def _seed_torch(seed: int) -> None:
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PeriodicNumericalEmbedding(nn.Module):
    """PLR (Periodic Linear-ReLU) 수치형 피처 임베딩 (Gorishniy et al., NeurIPS 2022)."""

    def __init__(self, n_features: int, n_frequencies: int = 8, d_out: int = 256, sigma: float = 0.25) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.proj = nn.Sequential(
            nn.Linear(n_features * (2 * n_frequencies + 1), d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)  # (B, F, K)
        periodic = torch.cat([x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(periodic.flatten(start_dim=1))


class ResNetBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DualBranchSeqPLRResNet(nn.Module):
    """6개월 시퀀스(Conv1d + BiGRU + Attention) + 정적/집계 PLR-ResNet 듀얼 브랜치 신경망."""

    def __init__(
        self,
        n_tab_feats: int,
        n_seq_feats: int,
        cat_cardinalities: list[int],
        d_tab: int = 320,
        d_seq: int = 96,
        dropout: float = 0.25,
        n_classes: int = 5,
    ) -> None:
        super().__init__()
        self.use_seq = n_seq_feats > 0
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(max(card + 2, 4), min(16, max(4, int(round(card**0.45 * 2))))) for card in cat_cardinalities]
        )
        cat_dim = sum(e.embedding_dim for e in self.cat_embs)

        self.plr = PeriodicNumericalEmbedding(n_tab_feats, n_frequencies=6, d_out=d_tab)
        self.tab_in = nn.Sequential(
            nn.Linear(d_tab + cat_dim, d_tab),
            nn.LayerNorm(d_tab),
            nn.SiLU(),
        )
        self.tab_blocks = nn.Sequential(
            ResNetBlock(d_tab, dropout=dropout),
            ResNetBlock(d_tab, dropout=dropout),
            ResNetBlock(d_tab, dropout=dropout),
        )

        if self.use_seq:
            self.seq_conv = nn.Sequential(
                nn.Conv1d(n_seq_feats, d_seq, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.seq_gru = nn.GRU(
                input_size=d_seq,
                hidden_size=d_seq // 2,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout * 0.5,
            )
            self.attn_score = nn.Linear(d_seq, 1)
            head_in = d_tab + d_seq * 2
        else:
            head_in = d_tab

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 192),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(192, n_classes),
        )

    def forward(
        self,
        x_tab: torch.Tensor,
        x_cat: torch.Tensor | None = None,
        x_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_tab = self.plr(x_tab)
        if x_cat is not None and len(self.cat_embs) > 0:
            c_list = [emb(x_cat[:, j].clamp(0, emb.num_embeddings - 1)) for j, emb in enumerate(self.cat_embs)]
            h_tab = self.tab_in(torch.cat([h_tab] + c_list, dim=-1))
        else:
            h_tab = self.tab_in(h_tab)
        h_tab = self.tab_blocks(h_tab)

        if self.use_seq and x_seq is not None:
            # x_seq: (B, 6, C)
            s = self.seq_conv(x_seq.transpose(1, 2)).transpose(1, 2)  # (B, 6, d_seq)
            s_out, _ = self.seq_gru(s)  # (B, 6, d_seq)
            attn_w = torch.softmax(self.attn_score(s_out), dim=1)  # (B, 6, 1)
            s_attn = torch.sum(s_out * attn_w, dim=1)  # (B, d_seq)
            s_last = s_out[:, -1, :]  # (B, d_seq)
            fused = torch.cat([h_tab, s_attn, s_last], dim=-1)
        else:
            fused = h_tab
        return self.head(fused)


class BatchEnsembleLinear(nn.Module):
    """TabM 핵심 연산: k개 독립 어댑터 (r_i, s_i)를 단일 행렬곱으로 동시 전파."""

    def __init__(self, in_features: int, out_features: int, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.ones(k, in_features))
        self.s = nn.Parameter(torch.ones(k, out_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.normal_(self.r, mean=1.0, std=0.1)
        nn.init.normal_(self.s, mean=1.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, D_in)
        scaled = x * self.r.unsqueeze(0)
        out = torch.matmul(scaled, self.weight.t())
        return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMClassifier(nn.Module):
    """TabM (BatchEnsemble MLP, ICLR 2025): k=16 암묵적 딥 앙상블 테이블 분류기."""

    def __init__(
        self,
        n_tab_feats: int,
        cat_cardinalities: list[int],
        k: int = 16,
        d_hidden: int = 384,
        dropout: float = 0.20,
        n_classes: int = 5,
    ) -> None:
        super().__init__()
        self.k = k
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(max(card + 2, 4), min(12, max(4, int(round(card**0.45 * 2))))) for card in cat_cardinalities]
        )
        cat_dim = sum(e.embedding_dim for e in self.cat_embs)
        self.in_norm = nn.LayerNorm(n_tab_feats + cat_dim)
        self.l1 = BatchEnsembleLinear(n_tab_feats + cat_dim, d_hidden, k=k)
        self.n1 = nn.LayerNorm(d_hidden)
        self.l2 = BatchEnsembleLinear(d_hidden, d_hidden, k=k)
        self.n2 = nn.LayerNorm(d_hidden)
        self.l3 = BatchEnsembleLinear(d_hidden, d_hidden // 2, k=k)
        self.n3 = nn.LayerNorm(d_hidden // 2)
        self.head = BatchEnsembleLinear(d_hidden // 2, n_classes, k=k)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_tab: torch.Tensor, x_cat: torch.Tensor | None = None) -> torch.Tensor:
        if x_cat is not None and len(self.cat_embs) > 0:
            c_list = [emb(x_cat[:, j].clamp(0, emb.num_embeddings - 1)) for j, emb in enumerate(self.cat_embs)]
            x = torch.cat([x_tab] + c_list, dim=-1)
        else:
            x = x_tab
        x = self.in_norm(x).unsqueeze(1).expand(-1, self.k, -1)  # (B, K, D)
        h = self.drop(F.silu(self.n1(self.l1(x))))
        h = h + self.drop(F.silu(self.n2(self.l2(h))))
        h = self.drop(F.silu(self.n3(self.l3(h))))
        return self.head(h)  # (B, K, C)


def _load_or_build_seq_tensor(raw_split_dir: Path, months: list[int], cache_path: Path) -> np.ndarray:
    """고객별 6개월 핵심 동적 시퀀스 텐서 (N, 6, C_seq) Float32 캐시 구축/로드."""
    split_name = raw_split_dir.name
    f_ref = raw_split_dir / "1.회원정보" / f"{months[0]}_{split_name}_회원정보.parquet"
    base_ids = pl.read_parquet(f_ref, columns=["ID"])
    n_cust = len(base_ids)

    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        c_seq = int(info["n_seq_feats"])
        if cache_path.stat().st_size == n_cust * len(months) * c_seq * 4:
            return np.memmap(cache_path, dtype=np.float32, mode="r", shape=(n_cust, len(months), c_seq))

    suffix_map = {
        "1.회원정보": "회원정보",
        "2.신용정보": "신용정보",
        "3.승인매출정보": "승인매출정보",
        "4.청구입금정보": "청구정보",
        "5.잔액정보": "잔액정보",
        "8.성과정보": "성과정보",
    }
    sentinels_f64 = [float(x) for x in (NEGATIVE_SENTINELS + POSITIVE_DATE_SENTINELS + [-99])]

    avail_by_dom: dict[str, list[str]] = {}
    all_seq_cols: list[str] = []
    for dom, cols in KEY_TEMPORAL_COLS.items():
        p0 = raw_split_dir / dom / f"{months[0]}_{split_name}_{suffix_map[dom]}.parquet"
        sch = set(pq.read_schema(p0).names)
        av = [c for c in cols if c in sch]
        avail_by_dom[dom] = av
        all_seq_cols.extend(av)

    c_seq = len(all_seq_cols)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mm_w = np.memmap(cache_path, dtype=np.float32, mode="w+", shape=(n_cust, len(months), c_seq))

    for m_idx, m in enumerate(months):
        col_cur = 0
        for dom, cols in avail_by_dom.items():
            if not cols:
                continue
            fpath = raw_split_dir / dom / f"{m}_{split_name}_{suffix_map[dom]}.parquet"
            df_m = pl.read_parquet(fpath, columns=cols).with_columns(
                [
                    pl.when(pl.col(c).cast(pl.Float64).is_in(sentinels_f64))
                    .then(None)
                    .otherwise(pl.col(c))
                    .cast(pl.Float32)
                    .alias(c)
                    for c in cols
                ]
            )
            arr = df_m.to_numpy().astype(np.float32, copy=False)
            mm_w[:, m_idx, col_cur : col_cur + len(cols)] = arr
            col_cur += len(cols)
            del df_m, arr
        gc.collect()

    mm_w.flush()
    del mm_w
    gc.collect()
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump({"n_seq_feats": c_seq, "cols": all_seq_cols}, f, ensure_ascii=False, indent=2)
    return np.memmap(cache_path, dtype=np.float32, mode="r", shape=(n_cust, len(months), c_seq))


def _fit_transform_tabular_fold(
    x_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold Train 내부에서만 signed-log1p + QuantileTransformer(normal) fit/transform (Zero Leakage)."""
    def _clean(a: np.ndarray) -> np.ndarray:
        a = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        return (np.sign(a) * np.log1p(np.abs(a))).astype(np.float32)

    tr_c, va_c, te_c = _clean(x_tr), _clean(x_va), _clean(x_te)
    qt = QuantileTransformer(
        n_quantiles=min(1000, len(tr_c)),
        output_distribution="normal",
        subsample=min(100_000, len(tr_c)),
        random_state=seed,
    )
    tr_out = np.clip(qt.fit_transform(tr_c), -5.0, 5.0).astype(np.float32)
    va_out = np.clip(qt.transform(va_c), -5.0, 5.0).astype(np.float32)
    te_out = np.clip(qt.transform(te_c), -5.0, 5.0).astype(np.float32)
    return tr_out, va_out, te_out


def _fit_transform_seq_fold(
    s_tr: np.ndarray,
    s_va: np.ndarray,
    s_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold Train 내부에서만 6개월 시퀀스 텐서 (N, 6, C) signed-log1p + 채널별 표준화."""
    def _slog(a: np.ndarray) -> np.ndarray:
        c = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(c) * np.log1p(np.abs(c))

    tr_s = _slog(s_tr)
    mu = tr_s.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(tr_s.std(axis=(0, 1), keepdims=True), 1e-4)

    tr_n = np.clip((tr_s - mu) / sd, -6.0, 6.0).astype(np.float32)
    va_n = np.clip((_slog(s_va) - mu) / sd, -6.0, 6.0).astype(np.float32)
    te_n = np.clip((_slog(s_te) - mu) / sd, -6.0, 6.0).astype(np.float32)
    return tr_n, va_n, te_n


def train_deep_nn_cv(
    exp_id: str,
    arch: str,
    train_paths: list[Path],
    test_paths: list[Path],
    ref_lgbm_exp_id: str | None = None,
    top_k_features: int = 420,
    cat_cols: list[str] | None = None,
    epochs: int = 24,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    logit_adj_tau: float = 0.0,
    seeds: tuple[int, ...] = (42,),
) -> dict[str, Any]:
    """RTX 4060 GPU `bf16` AMP 기반 5-Fold 딥러닝 학습기 (`seq_plr_resnet` / `tabm`)."""
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    months = cfg["project"]["months"]
    _seed_torch(seed)

    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    oof_dir = resolve_path(cfg["paths"]["oof_dir"])
    art_root = resolve_path(cfg["paths"]["artifacts_dir"])
    artifacts_dir = art_root / exp_id
    oof_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    cuda_info = detect_torch_cuda()
    device = torch.device("cuda" if cuda_info["available"] else "cpu")
    amp_dtype = torch.bfloat16 if cuda_info["bf16_supported"] else torch.float16
    use_amp = device.type == "cuda"
    print(f"[{exp_id}] Deep NN ({arch}) 시작 | device={device} ({cuda_info['device_name']}) | amp={amp_dtype if use_amp else 'off'}")

    folds_df = pd.read_parquet(processed_dir / "folds.parquet")
    y_all = folds_df["target"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    x_all, feat_names = load_feature_matrix(train_paths)
    x_test, feat_names_te = load_feature_matrix(test_paths)
    assert feat_names == feat_names_te
    n_base_feats = x_all.shape[1]

    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    cat_indices = [name_to_idx[c] for c in (cat_cols or []) if c in name_to_idx]
    cat_set = set(cat_indices)
    cat_cards: list[int] = []
    for ci in cat_indices:
        mx = int(max(np.nanmax(x_all[:, ci]), np.nanmax(x_test[:, ci])))
        cat_cards.append(max(2, mx + 2))

    use_seq = arch == "seq_plr_resnet"
    seq_tr_all = seq_te_all = None
    if use_seq:
        seq_tr_all = _load_or_build_seq_tensor(raw_dir / "train", months, interim_dir / "seq_tensor_train.dat")
        seq_te_all = _load_or_build_seq_tensor(raw_dir / "test", months, interim_dir / "seq_tensor_test.dat")
        print(f"  -> 6M 시퀀스 텐서 로드 완료: Train {seq_tr_all.shape}, Test {seq_te_all.shape}")

    oof_probs = np.zeros((len(y_all), 5), dtype=np.float32)
    test_probs = np.zeros((len(x_test), 5), dtype=np.float32)

    for fold_idx in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold_idx)[0]
        va_idx = np.where(folds == fold_idx)[0]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        sel_raw = _select_fold_feature_indices(art_root, ref_lgbm_exp_id, fold_idx, n_base_feats, top_k_features)
        num_idx = np.array([i for i in sel_raw if i not in cat_set], dtype=np.int64)

        x_tr_num, x_va_num, x_te_num = _fit_transform_tabular_fold(
            x_all[tr_idx][:, num_idx],
            x_all[va_idx][:, num_idx],
            x_test[:, num_idx],
            seed=seed + fold_idx * 17,
        )

        if cat_indices:
            x_tr_cat = np.clip(np.nan_to_num(x_all[tr_idx][:, cat_indices], nan=-1.0).astype(np.int64) + 1, 0, 10000)
            x_va_cat = np.clip(np.nan_to_num(x_all[va_idx][:, cat_indices], nan=-1.0).astype(np.int64) + 1, 0, 10000)
            x_te_cat = np.clip(np.nan_to_num(x_test[:, cat_indices], nan=-1.0).astype(np.int64) + 1, 0, 10000)
        else:
            x_tr_cat = np.zeros((len(tr_idx), 0), dtype=np.int64)
            x_va_cat = np.zeros((len(va_idx), 0), dtype=np.int64)
            x_te_cat = np.zeros((len(x_test), 0), dtype=np.int64)

        if use_seq and seq_tr_all is not None and seq_te_all is not None:
            s_tr, s_va, s_te = _fit_transform_seq_fold(seq_tr_all[tr_idx], seq_tr_all[va_idx], seq_te_all)
        else:
            s_tr = np.zeros((len(tr_idx), 1, 1), dtype=np.float32)
            s_va = np.zeros((len(va_idx), 1, 1), dtype=np.float32)
            s_te = np.zeros((len(x_test), 1, 1), dtype=np.float32)

        # Logit Adjustment 사전확률 벡터 (Fold Train 전용)
        cls_cnts = np.bincount(y_tr, minlength=5).astype(np.float64)
        priors = cls_cnts / cls_cnts.sum()
        log_priors_t = torch.tensor(np.log(np.clip(priors, 1e-8, 1.0)), dtype=torch.float32, device=device)

        tr_ds = TensorDataset(
            torch.from_numpy(x_tr_num),
            torch.from_numpy(x_tr_cat),
            torch.from_numpy(s_tr),
            torch.from_numpy(y_tr),
        )
        va_ds = TensorDataset(
            torch.from_numpy(x_va_num),
            torch.from_numpy(x_va_cat),
            torch.from_numpy(s_va),
        )
        te_ds = TensorDataset(
            torch.from_numpy(x_te_num),
            torch.from_numpy(x_te_cat),
            torch.from_numpy(s_te),
        )

        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=use_amp)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=use_amp)

        fold_val_pred = np.zeros((len(va_idx), 5), dtype=np.float64)
        fold_te_pred = np.zeros((len(x_test), 5), dtype=np.float64)

        for si, s_val in enumerate(seeds):
            _seed_torch(int(s_val) + fold_idx * 43 + si * 107)
            tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=use_amp)

            if arch == "seq_plr_resnet":
                model: nn.Module = DualBranchSeqPLRResNet(
                    n_tab_feats=x_tr_num.shape[1],
                    n_seq_feats=s_tr.shape[2] if use_seq else 0,
                    cat_cardinalities=cat_cards,
                    d_tab=320,
                    d_seq=96,
                    dropout=0.25,
                ).to(device)
            elif arch == "tabm":
                model = TabMClassifier(
                    n_tab_feats=x_tr_num.shape[1],
                    cat_cardinalities=cat_cards,
                    k=16,
                    d_hidden=384,
                    dropout=0.20,
                ).to(device)
            else:
                raise ValueError(f"지원하지 않는 아키텍처: {arch}")

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

            best_loss = float("inf")
            best_va_prob = np.zeros((len(va_idx), 5), dtype=np.float32)
            best_state: dict[str, torch.Tensor] | None = None
            patience = 5
            bad_epochs = 0

            for ep in range(epochs):
                model.train()
                for bx_tab, bx_cat, bx_seq, by in tr_loader:
                    bx_tab = bx_tab.to(device, non_blocking=True)
                    bx_cat = bx_cat.to(device, non_blocking=True)
                    bx_seq = bx_seq.to(device, non_blocking=True) if use_seq else None
                    by = by.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        if arch == "tabm":
                            logits_k = model(bx_tab, bx_cat)  # (B, K, 5)
                            if logit_adj_tau > 0.0:
                                logits_k = logits_k + logit_adj_tau * log_priors_t.view(1, 1, 5)
                            # 각 어댑터 헤드별 CE 평균 (TabM 표준 손실)
                            loss = F.cross_entropy(
                                logits_k.reshape(-1, 5),
                                by.unsqueeze(1).expand(-1, logits_k.shape[1]).reshape(-1),
                            )
                        else:
                            logits = model(bx_tab, bx_cat, bx_seq)
                            if logit_adj_tau > 0.0:
                                logits = logits + logit_adj_tau * log_priors_t.view(1, 5)
                            loss = F.cross_entropy(logits, by)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                scheduler.step()

                # Validation 평가 (Logit Adjustment 학습 시 tau*log(pi)를 복원해 실제 사후확률 P(y|x)로 LogLoss 산출)
                model.eval()
                va_preds_list: list[np.ndarray] = []
                with torch.no_grad():
                    for bx_tab, bx_cat, bx_seq in va_loader:
                        bx_tab = bx_tab.to(device, non_blocking=True)
                        bx_cat = bx_cat.to(device, non_blocking=True)
                        bx_seq = bx_seq.to(device, non_blocking=True) if use_seq else None
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            if arch == "tabm":
                                logits_k = model(bx_tab, bx_cat).float()  # (B, K, 5)
                                if logit_adj_tau > 0.0:
                                    logits_k = logits_k + logit_adj_tau * log_priors_t.view(1, 1, 5)
                                probs_b = torch.softmax(logits_k, dim=-1).mean(dim=1)
                            else:
                                logits = model(bx_tab, bx_cat, bx_seq).float()
                                if logit_adj_tau > 0.0:
                                    logits = logits + logit_adj_tau * log_priors_t.view(1, 5)
                                probs_b = torch.softmax(logits, dim=-1)
                        va_preds_list.append(probs_b.cpu().numpy())

                va_prob = np.vstack(va_preds_list)
                va_prob_c = np.clip(va_prob, 1e-7, 1.0)
                va_loss = float(-np.mean(np.log(va_prob_c[np.arange(len(y_va)), y_va])))
                if va_loss < best_loss - 1e-5:
                    best_loss = va_loss
                    best_va_prob = va_prob.astype(np.float32)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        break

            assert best_state is not None
            model.load_state_dict(best_state)
            torch.save(best_state, artifacts_dir / f"{arch}_fold{fold_idx}_s{si}.pt")
            model.eval()

            te_preds_list: list[np.ndarray] = []
            with torch.no_grad():
                for bx_tab, bx_cat, bx_seq in te_loader:
                    bx_tab = bx_tab.to(device, non_blocking=True)
                    bx_cat = bx_cat.to(device, non_blocking=True)
                    bx_seq = bx_seq.to(device, non_blocking=True) if use_seq else None
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        if arch == "tabm":
                            logits_k = model(bx_tab, bx_cat).float()
                            if logit_adj_tau > 0.0:
                                logits_k = logits_k + logit_adj_tau * log_priors_t.view(1, 1, 5)
                            probs_b = torch.softmax(logits_k, dim=-1).mean(dim=1)
                        else:
                            logits = model(bx_tab, bx_cat, bx_seq).float()
                            if logit_adj_tau > 0.0:
                                logits = logits + logit_adj_tau * log_priors_t.view(1, 5)
                            probs_b = torch.softmax(logits, dim=-1)
                    te_preds_list.append(probs_b.cpu().numpy())

            fold_val_pred += best_va_prob / len(seeds)
            fold_te_pred += np.vstack(te_preds_list) / len(seeds)
            del model, optimizer, scheduler, best_state
            cleanup_gpu()

        oof_probs[va_idx] = fold_val_pred.astype(np.float32)
        test_probs += (fold_te_pred / 5.0).astype(np.float32)
        fold_raw_m = evaluate_predictions(y_va, np.argmax(fold_val_pred, axis=1))
        print(
            f"  [NN {arch} Fold {fold_idx}] best_logloss={best_loss:.5f} | "
            f"Raw Macro F1={fold_raw_m['macro_f1']:.5f} | {time.time()-f_t0:.1f}s | RAM {get_process_memory_mb():.0f} MB"
        )
        del x_tr_num, x_va_num, x_te_num, x_tr_cat, x_va_cat, x_te_cat, s_tr, s_va, s_te, tr_ds, va_ds, te_ds
        cleanup_gpu()

    del x_all, x_test
    cleanup_gpu()

    oof_path = oof_dir / f"{exp_id}_oof.npy"
    test_path = oof_dir / f"{exp_id}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    post_res = nested_oof_postprocess(oof_probs, y_all.astype(np.int32), folds, n_rounds=4, reg_strength=2e-5)
    prob_res = evaluate_probabilities(y_all.astype(np.int32), oof_probs)
    print("\n" + "=" * 92)
    print(format_prob_summary(prob_res, prefix=f"{exp_id} NN({arch}) PROB OOF"))
    print(format_metrics_summary(post_res["raw_metrics"], prefix=f"{exp_id} RAW OOF"))
    print(format_metrics_summary(post_res["nested_metrics"], prefix=f"{exp_id} NESTED-POST OOF"))
    print("=" * 92)

    summary = {
        "exp_id": exp_id,
        "model_family": f"PyTorch {arch} ({device})",
        "seeds": list(seeds),
        "top_k_features": top_k_features,
        "logit_adj_tau": logit_adj_tau,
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
