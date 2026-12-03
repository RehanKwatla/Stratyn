"""Stage 4 & 5 (Phase 5.4/5.5): Candidate Model Architectures, Tabular Summary & PyTorch Multi-Task Nets."""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge


# ----------------------------------------------------------------------------
# Causal Tabular Multi-Lag Summary Builder (from 30-bar sequence (N, L, F))
# ----------------------------------------------------------------------------
def build_causal_tabular_summary(seq: np.ndarray) -> np.ndarray:
    """Convert scaled sequence (N, L, F) into causal tabular summary (N, 4*F).

    Uses ONLY bars inside [t-L+1 .. t]:
      1) X_t (latest bar)
      2) X_t - X_{t-5} (5-bar feature change)
      3) mean(X_{t-4:t}) (5-bar smoothed level)
      4) std(X_{t-14:t}) (15-bar feature dispersion)
    """
    x_t = seq[:, -1, :]
    x_d5 = x_t - seq[:, -6, :] if seq.shape[1] >= 6 else np.zeros_like(x_t)
    x_m5 = np.mean(seq[:, -5:, :], axis=1)
    x_s15 = np.std(seq[:, -15:, :], axis=1)
    return np.concatenate([x_t, x_d5, x_m5, x_s15], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------
# Candidate 1: Linear Multi-Task Baseline (Ridge + LogisticRegression)
# ----------------------------------------------------------------------------
class LinearMultiTaskModel:
    arch_name = "linear_baseline"

    def __init__(self, reg_names: list[str], clf_names: list[str], alpha: float = 50.0, c_reg: float = 0.2):
        self.reg_names = list(reg_names)
        self.clf_names = list(clf_names)
        self.alpha = alpha
        self.c_reg = c_reg
        self.reg_models: dict[str, Ridge] = {}
        self.clf_models: dict[str, LogisticRegression] = {}
        self.train_info: dict[str, Any] = {}

    def fit(self, seq_tr: np.ndarray, y_reg_tr: np.ndarray, y_clf_tr: np.ndarray,
            seq_va: np.ndarray, y_reg_va: np.ndarray, y_clf_va: np.ndarray) -> dict[str, Any]:
        t0 = time.time()
        x_tr = seq_tr[:, -1, :]
        for i, name in enumerate(self.reg_names):
            m = Ridge(alpha=self.alpha)
            m.fit(x_tr, y_reg_tr[:, i])
            self.reg_models[name] = m
        for i, name in enumerate(self.clf_names):
            m = LogisticRegression(C=self.c_reg, max_iter=500)
            m.fit(x_tr, y_clf_tr[:, i].astype(int))
            self.clf_models[name] = m
        self.train_info = {"duration_sec": round(time.time() - t0, 2), "n_params": int(x_tr.shape[1] * (len(self.reg_names) + len(self.clf_names)))}
        return self.train_info

    def predict(self, seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = seq[:, -1, :]
        reg_p = np.column_stack([self.reg_models[n].predict(x) for n in self.reg_names]).astype(np.float32)
        clf_p = np.column_stack([self.clf_models[n].predict_proba(x)[:, 1] for n in self.clf_names]).astype(np.float32)
        return reg_p, clf_p


# ----------------------------------------------------------------------------
# Candidate 2: HistGradientBoosting Multi-Lag Tabular Model
# ----------------------------------------------------------------------------
class HGBMultiTaskModel:
    arch_name = "hist_gbm_multilag"

    def __init__(self, reg_names: list[str], clf_names: list[str], max_iter: int = 160,
                 max_leaf_nodes: int = 31, min_samples_leaf: int = 80, l2_regularization: float = 2.0,
                 learning_rate: float = 0.05, seed: int = 42):
        self.reg_names = list(reg_names)
        self.clf_names = list(clf_names)
        self.params = dict(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            learning_rate=learning_rate,
            early_stopping=True,
            validation_fraction=None,
            n_iter_no_change=15,
            random_state=seed,
        )
        self.reg_models: dict[str, HistGradientBoostingRegressor] = {}
        self.clf_models: dict[str, HistGradientBoostingClassifier] = {}
        self.train_info: dict[str, Any] = {}

    def fit(self, seq_tr: np.ndarray, y_reg_tr: np.ndarray, y_clf_tr: np.ndarray,
            seq_va: np.ndarray, y_reg_va: np.ndarray, y_clf_va: np.ndarray) -> dict[str, Any]:
        t0 = time.time()
        x_tr = build_causal_tabular_summary(seq_tr)
        x_va = build_causal_tabular_summary(seq_va)
        n_trees = 0
        # Fit once up to max_iter, then pick optimal iteration on chronological Val via staged_predict
        for i, name in enumerate(self.reg_names):
            m_full = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=self.params["max_iter"],
                max_leaf_nodes=self.params["max_leaf_nodes"],
                min_samples_leaf=self.params["min_samples_leaf"],
                l2_regularization=self.params["l2_regularization"],
                learning_rate=self.params["learning_rate"],
                max_bins=128, early_stopping=False, random_state=self.params["random_state"],
            )
            m_full.fit(x_tr, y_reg_tr[:, i])
            best_loss = float("inf")
            best_iter = len(m_full._predictors)
            yv = y_reg_va[:, i]
            for it, pred_va in enumerate(m_full.staged_predict(x_va), start=1):
                if it % 10 != 0 and it != len(m_full._predictors):
                    continue
                vloss = float(np.mean((pred_va - yv) ** 2))
                if vloss < best_loss:
                    best_loss = vloss
                    best_iter = it
            m_full._predictors = m_full._predictors[:best_iter]
            self.reg_models[name] = m_full
            n_trees += best_iter

        for i, name in enumerate(self.clf_names):
            m_full = HistGradientBoostingClassifier(
                loss="log_loss", max_iter=self.params["max_iter"],
                max_leaf_nodes=self.params["max_leaf_nodes"],
                min_samples_leaf=self.params["min_samples_leaf"],
                l2_regularization=self.params["l2_regularization"],
                learning_rate=self.params["learning_rate"],
                max_bins=128, early_stopping=False, random_state=self.params["random_state"],
            )
            m_full.fit(x_tr, y_clf_tr[:, i].astype(int))
            best_loss = float("inf")
            best_iter = len(m_full._predictors)
            yv = y_clf_va[:, i].astype(int)
            for it, proba_va in enumerate(m_full.staged_predict_proba(x_va), start=1):
                if it % 10 != 0 and it != len(m_full._predictors):
                    continue
                p_va = np.clip(proba_va[:, 1], 1e-6, 1 - 1e-6)
                vloss = float(-np.mean(yv * np.log(p_va) + (1 - yv) * np.log(1 - p_va)))
                if vloss < best_loss:
                    best_loss = vloss
                    best_iter = it
            m_full._predictors = m_full._predictors[:best_iter]
            self.clf_models[name] = m_full
            n_trees += best_iter

        self.train_info = {"duration_sec": round(time.time() - t0, 2), "total_trees": int(n_trees), "n_params": int(n_trees * self.params["max_leaf_nodes"])}
        return self.train_info

    def predict(self, seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = build_causal_tabular_summary(seq)
        reg_p = np.column_stack([self.reg_models[n].predict(x) for n in self.reg_names]).astype(np.float32)
        clf_p = np.column_stack([self.clf_models[n].predict_proba(x)[:, 1] for n in self.clf_names]).astype(np.float32)
        return reg_p, clf_p


# ----------------------------------------------------------------------------
# PyTorch Sequence Multi-Task Models: Causal TCN, GRU, Causal Transformer
# ----------------------------------------------------------------------------
class _CausalConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, out_ch)
        self.norm2 = nn.GroupNorm(4, out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.pad(x, (self.pad, 0))
        y = self.drop(F.gelu(self.norm1(self.conv1(y))))
        y = F.pad(y, (self.pad, 0))
        y = self.drop(F.gelu(self.norm2(self.conv2(y))))
        return y + self.res(x)


class CausalTCNMultiTaskNet(nn.Module):
    arch_name = "causal_tcn_multitask"

    def __init__(self, n_features: int, n_reg: int, n_clf: int, channels: int = 48, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(n_features, channels)
        self.blocks = nn.Sequential(
            _CausalConvBlock(channels, channels, kernel_size=3, dilation=1, dropout=dropout),
            _CausalConvBlock(channels, channels, kernel_size=3, dilation=2, dropout=dropout),
            _CausalConvBlock(channels, channels, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.norm = nn.LayerNorm(channels)
        self.head = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(channels, n_reg)
        self.clf_head = nn.Linear(channels, n_clf)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: (B, L, F)
        h = self.in_proj(seq).transpose(1, 2)  # (B, C, L)
        h = self.blocks(h).transpose(1, 2)     # (B, L, C)
        last = self.norm(h[:, -1, :])
        pooled = self.norm(h.mean(dim=1))
        z = self.head(torch.cat([last, pooled], dim=1))
        return self.reg_head(z), self.clf_head(z)


class GRUMultiTaskNet(nn.Module):
    arch_name = "gru_multitask"

    def __init__(self, n_features: int, n_reg: int, n_clf: int, hidden: int = 64, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.reg_head = nn.Linear(hidden, n_reg)
        self.clf_head = nn.Linear(hidden, n_clf)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(seq)
        z = self.head(self.norm(out[:, -1, :]))
        return self.reg_head(z), self.clf_head(z)


class CausalTransformerMultiTaskNet(nn.Module):
    arch_name = "causal_transformer_multitask"

    def __init__(self, n_features: int, n_reg: int, n_clf: int, d_model: int = 48, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.25, seq_len: int = 30):
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        self.reg_head = nn.Linear(d_model, n_reg)
        self.clf_head = nn.Linear(d_model, n_clf)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        L = seq.shape[1]
        h = self.in_proj(seq) + self.pos_emb[:, :L, :]
        mask = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=mask)
        z = self.head(self.norm(h[:, -1, :]))
        return self.reg_head(z), self.clf_head(z)


def train_pytorch_multitask(
    net: nn.Module,
    seq_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    y_clf_tr: np.ndarray,
    seq_va: np.ndarray,
    y_reg_va: np.ndarray,
    y_clf_va: np.ndarray,
    epochs: int = 22,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    patience: int = 5,
    noise_std: float = 0.03,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch Multi-Task Sequence Model with Huber regression + BCE probability losses, grad monitoring, and early stopping."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cpu")
    net = net.to(device)

    # Standardize regression targets on train only for balanced multi-task gradient scale
    reg_mean = np.mean(y_reg_tr, axis=0).astype(np.float32)
    reg_std = np.std(y_reg_tr, axis=0).astype(np.float32)
    reg_std = np.where(reg_std > 1e-6, reg_std, 1.0)

    y_reg_tr_n = ((y_reg_tr - reg_mean) / reg_std).astype(np.float32)
    y_reg_va_n = ((y_reg_va - reg_mean) / reg_std).astype(np.float32)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    n_tr = len(seq_tr)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    wait = 0
    history = {"train_loss": [], "val_loss": [], "val_reg_loss": [], "val_clf_loss": [], "grad_norm": []}

    # Subsample validation evenly for per-epoch early-stopping speed (full val evaluated after training)
    va_step = max(1, len(seq_va) // 25000)
    x_va_t = torch.from_numpy(seq_va[::va_step])
    yr_va_t = torch.from_numpy(y_reg_va_n[::va_step])
    yc_va_t = torch.from_numpy(y_clf_va[::va_step].astype(np.float32))

    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        ep_losses = []
        ep_grads = []
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s + batch_size]
            xb = torch.from_numpy(seq_tr[idx])
            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * noise_std
            yrb = torch.from_numpy(y_reg_tr_n[idx])
            ycb = torch.from_numpy(y_clf_tr[idx].astype(np.float32))

            opt.zero_grad()
            pr, pc_logits = net(xb)
            l_reg = F.smooth_l1_loss(pr, yrb, beta=1.0)
            l_clf = F.binary_cross_entropy_with_logits(pc_logits, ycb)
            loss = l_reg + l_clf
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            opt.step()
            ep_losses.append(float(loss.item()))
            ep_grads.append(gnorm)
        sched.step()

        # Chronological Validation evaluation in chunks
        net.eval()
        val_r_list, val_c_list = [], []
        n_va_sub = len(x_va_t)
        with torch.inference_mode():
            for s in range(0, n_va_sub, 4096):
                pr_v, pc_v = net(x_va_t[s:s + 4096])
                val_r_list.append(float(F.smooth_l1_loss(pr_v, yr_va_t[s:s + 4096], beta=1.0).item()) * len(pr_v))
                val_c_list.append(float(F.binary_cross_entropy_with_logits(pc_v, yc_va_t[s:s + 4096]).item()) * len(pc_v))
        v_reg = sum(val_r_list) / n_va_sub
        v_clf = sum(val_c_list) / n_va_sub
        v_tot = v_reg + v_clf

        history["train_loss"].append(round(float(np.mean(ep_losses)), 5))
        history["val_loss"].append(round(v_tot, 5))
        history["val_reg_loss"].append(round(v_reg, 5))
        history["val_clf_loss"].append(round(v_clf, 5))
        history["grad_norm"].append(round(float(np.mean(ep_grads)), 4))

        if v_tot < best_val_loss - 1e-5:
            best_val_loss = v_tot
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = ep
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    n_params = sum(p.numel() for p in net.parameters())
    info = {
        "duration_sec": round(time.time() - t0, 2),
        "n_params": int(n_params),
        "best_epoch": best_epoch,
        "epochs_ran": len(history["train_loss"]),
        "best_val_loss": round(best_val_loss, 5),
        "reg_mean": reg_mean.tolist(),
        "reg_std": reg_std.tolist(),
        "history": history,
    }
    return net, info


@torch.no_grad()
def predict_pytorch_multitask(net: nn.Module, seq: np.ndarray, reg_mean: np.ndarray, reg_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    regs, probs = [], []
    for s in range(0, len(seq), 2048):
        xb = torch.from_numpy(seq[s:s + 2048])
        pr, pc = net(xb)
        regs.append(pr.numpy() * reg_std + reg_mean)
        probs.append(torch.sigmoid(pc).numpy())
    return np.vstack(regs).astype(np.float32), np.vstack(probs).astype(np.float32)
