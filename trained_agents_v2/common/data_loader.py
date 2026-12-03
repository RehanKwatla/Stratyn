"""Memory-safe sequence & tabular data loader for STRATYN ML V2 with train-only scaling."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trained_agents_v2.common.splits import apply_preprocessor, fit_train_preprocessor
from trained_agents_v2.common.specs import SPECIALIST_SPECS

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "artifacts" / "ml" / "v2" / "datasets" / "v2_panel_master.parquet"


def load_v2_panel() -> pd.DataFrame:
    return pd.read_parquet(PANEL_PATH)


def extract_specialist_sequences(
    panel: pd.DataFrame,
    specialist_id: str,
    split_name: str,
    cohort_filter: str = "in_train_pool",
    seq_len: int = 30,
    stride: int = 1,
    preprocessor: dict[str, Any] | None = None,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Extract strictly isolated sequences (N, seq_len, F), regression targets, clf targets, and metadata.

    Guarantees:
      - Sequences are sliced strictly within a single symbol (zero cross-symbol bleeding).
      - Because `split` already enforces `seq_start_date >= split_raw_start` and `outcome_end_date <= split_end`,
        indices `[i - seq_len + 1 : i + 1]` lie 100% inside the split's raw window.
      - Preprocessor is fit ONLY when `preprocessor is None` (which is allowed only for `split_name == 'train'`).
    """
    spec = SPECIALIST_SPECS[specialist_id]
    fcols = spec.feature_columns
    rcols = spec.reg_targets
    ccols = spec.clf_targets

    if preprocessor is None and split_name != "train":
        raise ValueError(f"Preprocessor must be provided from train split for split={split_name} (leakage guard!)")

    sub = panel[panel[cohort_filter] == True].sort_values(["symbol", "date"]).reset_index(drop=True)  # noqa: E712

    # First pass if fitting preprocessor on train rows only
    if preprocessor is None:
        tr_mask = (sub["split"] == "train").to_numpy()
        X_fit = sub.loc[tr_mask, fcols].to_numpy(dtype=np.float32)
        preprocessor = fit_train_preprocessor(X_fit, fcols, clip=5.0)

    # Extract sequences per symbol
    seq_chunks = []
    reg_chunks = []
    clf_chunks = []
    meta_chunks = []

    req_targets = rcols + ccols
    for sym, grp in sub.groupby("symbol", sort=False):
        grp = grp.reset_index(drop=True)
        m_split = (grp["split"] == split_name).to_numpy()
        if not np.any(m_split):
            continue
        valid_tgt = grp[req_targets].notna().all(axis=1).to_numpy()
        cand_idx = np.where(m_split & valid_tgt)[0]
        cand_idx = cand_idx[cand_idx >= seq_len - 1]
        if stride > 1 and len(cand_idx) > 0:
            cand_idx = cand_idx[::stride]
        if len(cand_idx) == 0:
            continue

        raw_X = grp[fcols].to_numpy(dtype=np.float32)
        scaled_X = apply_preprocessor(raw_X, preprocessor)

        # Build sliding windows for candidate indices only (memory-efficient)
        windows = np.lib.stride_tricks.sliding_window_view(scaled_X, seq_len, axis=0)
        # sliding_window_view on axis=0 produces shape (N - L + 1, F, L) -> transpose to (N - L + 1, L, F)
        seq_sym = np.transpose(windows[cand_idx - (seq_len - 1)], (0, 2, 1)).astype(np.float32)

        seq_chunks.append(seq_sym)
        reg_chunks.append(grp.loc[cand_idx, rcols].to_numpy(dtype=np.float32))
        clf_chunks.append(grp.loc[cand_idx, ccols].to_numpy(dtype=np.float32))
        meta_chunks.append(
            grp.loc[
                cand_idx,
                [
                    "symbol", "date", "adj_open", "adj_close",
                    spec.primary_eval_ret_col,
                    "fwd_ret_5", "fwd_ret_10", "fwd_ret_20",
                    "regime_mkt_dir", "regime_vol", "regime_trend", "regime_behaviour", "regime_liquidity",
                    "in_eval_30", "in_bluechips_12", "in_phase27_6", "in_unseen_100",
                    "is_previously_exposed_quant_window",
                ],
            ].copy()
        )

    if not seq_chunks:
        raise RuntimeError(f"No valid samples for {specialist_id} split={split_name} cohort={cohort_filter}")

    seq_all = np.concatenate(seq_chunks, axis=0)
    reg_all = np.concatenate(reg_chunks, axis=0)
    clf_all = np.concatenate(clf_chunks, axis=0)
    meta_all = pd.concat(meta_chunks, ignore_index=True)

    if max_samples is not None and len(seq_all) > max_samples:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(seq_all), size=max_samples, replace=False))
        seq_all = seq_all[keep]
        reg_all = reg_all[keep]
        clf_all = clf_all[keep]
        meta_all = meta_all.iloc[keep].reset_index(drop=True)

    return seq_all, reg_all, clf_all, meta_all, preprocessor
