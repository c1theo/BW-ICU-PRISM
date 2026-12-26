"""PyTorch RTX 4060 Multi-Scale 1D-CNN + Learnable-Decay GRU-D Bidirectional Network
for 48-hour irregular ICU physiological trajectories (PhysioNet 2012).
"""
from __future__ import annotations

import copy
import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


def fit_tensor_scaler(
    X_tensor_train: np.ndarray,
    X_static_train: np.ndarray,
) -> dict:
    """Fit per-channel physiological mean/std and static medians/stds STRICTLY on training fold."""
    # X_tensor_train: (N, 48, 37, 3) -> ch0=val (NaN if missing), ch1=mask, ch2=dt
    vals = X_tensor_train[..., 0]  # (N, 48, 37)
    n_dyn = vals.shape[-1]
    dyn_mean = np.zeros(n_dyn, dtype=np.float32)
    dyn_std = np.ones(n_dyn, dtype=np.float32)
    for j in range(n_dyn):
        col = vals[:, :, j]
        valid = col[np.isfinite(col)]
        if len(valid) > 10:
            # Robust mean/std clipping extreme 0.5%-99.5% outliers for stable neural gradients
            lo, hi = np.percentile(valid, [0.5, 99.5])
            clipped = np.clip(valid, lo, hi)
            dyn_mean[j] = float(clipped.mean())
            s = float(clipped.std())
            dyn_std[j] = s if s > 1e-5 else 1.0

    n_stat = X_static_train.shape[-1]
    stat_med = np.zeros(n_stat, dtype=np.float32)
    stat_std = np.ones(n_stat, dtype=np.float32)
    for j in range(n_stat):
        col = X_static_train[:, j]
        valid = col[np.isfinite(col)]
        if len(valid) > 0:
            stat_med[j] = float(np.median(valid))
            s = float(np.std(valid))
            stat_std[j] = s if s > 1e-5 else 1.0

    return {
        "dyn_mean": dyn_mean,
        "dyn_std": dyn_std,
        "stat_med": stat_med,
        "stat_std": stat_std,
    }


def transform_tensor_and_static(
    X_tensor: np.ndarray,
    X_static: np.ndarray,
    scaler: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Produce standardized forward-filled value tensor, mask, delta_t, and standardized static vector."""
    vals = X_tensor[..., 0].copy()  # (N, 48, 37)
    mask = X_tensor[..., 1].copy()
    dt = X_tensor[..., 2].copy()

    # Standardize observed values using train-only stats
    obs = np.isfinite(vals)
    z = np.zeros_like(vals, dtype=np.float32)
    z[obs] = (vals[obs] - np.broadcast_to(scaler["dyn_mean"], vals.shape)[obs]) / np.broadcast_to(scaler["dyn_std"], vals.shape)[obs]
    z = np.clip(z, -6.0, 6.0)

    # Forward-fill last observed standardized value per patient & channel for GRU-D decay
    n_samples, t_len, n_dyn = z.shape
    z_ff = np.zeros_like(z, dtype=np.float32)
    last_val = np.zeros((n_samples, n_dyn), dtype=np.float32)
    for t in range(t_len):
        m_t = mask[:, t, :] > 0.5
        last_val = np.where(m_t, z[:, t, :], last_val)
        z_ff[:, t, :] = last_val

    # Standardize static vector
    xs = X_static.copy().astype(np.float32)
    for j in range(xs.shape[1]):
        nan_m = ~np.isfinite(xs[:, j])
        xs[nan_m, j] = scaler["stat_med"][j]
    xs = np.clip((xs - scaler["stat_med"]) / scaler["stat_std"], -6.0, 6.0)
    return z_ff, mask.astype(np.float32), dt.astype(np.float32), xs


class TemporalGRUDCNN(nn.Module):
    """Learnable-Decay GRU-D Input + Multi-Scale Dilated 1D-CNN + BiGRU + Attention Pooling."""

    def __init__(self, n_dyn: int = 37, n_static: int = 22, hidden: int = 96, dropout: float = 0.25):
        super().__init__()
        # Learnable per-channel exponential decay rate for GRU-D missingness decay
        self.decay_w = nn.Parameter(torch.ones(n_dyn) * 2.0)
        self.decay_b = nn.Parameter(torch.zeros(n_dyn))

        in_ch = n_dyn * 3  # [x_decayed, mask, delta_t]
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Multi-scale 1D Temporal CNN branch (local 3h & medium 9h dilated receptive fields)
        self.conv_local = nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1)
        self.conv_med = nn.Conv1d(hidden, hidden // 2, kernel_size=5, padding=4, dilation=2)
        self.conv_norm = nn.LayerNorm(hidden)
        self.conv_drop = nn.Dropout(dropout)

        # Bidirectional GRU over fused hourly sequence
        self.bigru = nn.GRU(
            input_size=hidden * 2,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden * 2, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

        # Static + Acuity + Missingness Context branch
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        # Head combining Attention-pooled BiGRU, Last-hour BiGRU, Max-pooled BiGRU, CNN-pool, Static
        fused_dim = (hidden * 2) * 3 + hidden + 48
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x_ff: torch.Tensor, mask: torch.Tensor, dt: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        # GRU-D exponential decay toward 0 (empirical mean in standardized space)
        gamma = torch.exp(-F.relu(dt * self.decay_w.view(1, 1, -1) + self.decay_b.view(1, 1, -1)))
        x_dec = mask * x_ff + (1.0 - mask) * (gamma * x_ff)
        seq_in = torch.cat([x_dec, mask, dt], dim=-1)  # (B, 48, 3*n_dyn)
        h_in = self.in_proj(seq_in)  # (B, 48, H)

        # Multi-scale 1D-CNN
        hc = h_in.transpose(1, 2)  # (B, H, 48)
        c1 = F.gelu(self.conv_local(hc))
        c2 = F.gelu(self.conv_med(hc))
        c_cat = torch.cat([c1, c2], dim=1).transpose(1, 2)  # (B, 48, H)
        c_out = self.conv_drop(self.conv_norm(c_cat + h_in))

        # BiGRU over [h_in, c_out]
        gru_in = torch.cat([h_in, c_out], dim=-1)
        gru_out, _ = self.bigru(gru_in)  # (B, 48, 2H)

        # Temporal attention pooling
        w_attn = torch.softmax(self.attn_score(gru_out), dim=1)  # (B, 48, 1)
        h_attn = torch.sum(gru_out * w_attn, dim=1)
        h_last = gru_out[:, -1, :]
        h_max = torch.max(gru_out, dim=1).values
        c_pool = torch.mean(c_out, dim=1)

        s_emb = self.static_mlp(x_stat)
        fused = torch.cat([h_attn, h_last, h_max, c_pool, s_emb], dim=-1)
        return self.head(fused).squeeze(-1)


def train_eval_temporal_fold(
    X_t_tr: np.ndarray,
    X_s_tr: np.ndarray,
    y_tr: np.ndarray,
    X_t_va: np.ndarray,
    X_s_va: np.ndarray,
    y_va: np.ndarray,
    X_t_b: np.ndarray,
    X_s_b: np.ndarray,
    X_t_c: np.ndarray,
    X_s_c: np.ndarray,
    seed: int = 42,
    epochs: int = 28,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    device: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train TemporalGRUDCNN on one set-a fold strictly using fold-val early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    scaler = fit_tensor_scaler(X_t_tr, X_s_tr)
    tr_ff, tr_m, tr_dt, tr_s = transform_tensor_and_static(X_t_tr, X_s_tr, scaler)
    va_ff, va_m, va_dt, va_s = transform_tensor_and_static(X_t_va, X_s_va, scaler)
    b_ff, b_m, b_dt, b_s = transform_tensor_and_static(X_t_b, X_s_b, scaler)
    c_ff, c_m, c_dt, c_s = transform_tensor_and_static(X_t_c, X_s_c, scaler)

    ds_tr = TensorDataset(
        torch.from_numpy(tr_ff), torch.from_numpy(tr_m),
        torch.from_numpy(tr_dt), torch.from_numpy(tr_s),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TemporalGRUDCNN(n_dyn=tr_ff.shape[-1], n_static=tr_s.shape[-1], hidden=96, dropout=0.25).to(dev)
    # Mild positive class weighting keeps probabilities well-shaped while improving recall
    pos_rate = float(np.mean(y_tr))
    pos_weight = torch.tensor([min(3.0, (1.0 - pos_rate) / max(pos_rate, 0.05) * 0.5)], dtype=torch.float32, device=dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    def _predict(ff: np.ndarray, m: np.ndarray, dt: np.ndarray, s: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(ff), 512):
                logits = model(
                    torch.from_numpy(ff[i:i+512]).to(dev),
                    torch.from_numpy(m[i:i+512]).to(dev),
                    torch.from_numpy(dt[i:i+512]).to(dev),
                    torch.from_numpy(s[i:i+512]).to(dev),
                )
                preds.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float64)

    best_auc = -1.0
    best_state = None
    patience = 7
    no_imp = 0

    for ep in range(epochs):
        model.train()
        for b_xff, b_msk, b_del, b_st, b_y in dl_tr:
            b_xff = b_xff.to(dev)
            b_msk = b_msk.to(dev)
            b_del = b_del.to(dev)
            b_st = b_st.to(dev)
            b_y = b_y.to(dev)
            # Mild Gaussian feature noise augmentation on observed trajectories
            b_xff = b_xff + 0.03 * torch.randn_like(b_xff) * b_msk
            optimizer.zero_grad(set_to_none=True)
            logits = model(b_xff, b_msk, b_del, b_st)
            # Label smoothing 0.01
            y_sm = b_y * 0.99 + 0.005
            loss = criterion(logits, y_sm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        p_va = _predict(va_ff, va_m, va_dt, va_s)
        auc = float(roc_auc_score(y_va, p_va))
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    p_va = _predict(va_ff, va_m, va_dt, va_s)
    p_b = _predict(b_ff, b_m, b_dt, b_s)
    p_c = _predict(c_ff, c_m, c_dt, c_s)
    return p_va, p_b, p_c, best_auc
