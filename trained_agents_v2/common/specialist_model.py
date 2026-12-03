"""Unified V2 Specialist Persistence & Inference Wrapper (supports Linear, HistGBM, TCN, GRU, Transformer)."""
from __future__ import annotations

import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from trained_agents_v2.common.architectures import (
    CausalTCNMultiTaskNet,
    CausalTransformerMultiTaskNet,
    GRUMultiTaskNet,
    predict_pytorch_multitask,
)
from trained_agents_v2.common.evaluation import apply_calibrators
from trained_agents_v2.common.features import build_all_v2_features, build_benchmark_context_features
from trained_agents_v2.common.specs import SPECIALIST_SPECS, V2PredictionOutput
from trained_agents_v2.common.splits import apply_preprocessor


def sha256_bytes_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_torch_net(arch_name: str, n_features: int, n_reg: int, n_clf: int, model_kwargs: dict[str, Any]) -> torch.nn.Module:
    if arch_name == "causal_tcn_multitask":
        return CausalTCNMultiTaskNet(n_features, n_reg, n_clf, **model_kwargs)
    if arch_name == "gru_multitask":
        return GRUMultiTaskNet(n_features, n_reg, n_clf, **model_kwargs)
    if arch_name == "causal_transformer_multitask":
        return CausalTransformerMultiTaskNet(n_features, n_reg, n_clf, **model_kwargs)
    raise ValueError(f"Unknown torch architecture: {arch_name}")


class SpecialistV2Model:
    """Unified V2 Specialist model container (architecture-agnostic inference + calibration + output contract)."""

    VERSION = "2.0.0"
    FEATURE_VERSION = "2.0.0"

    def __init__(
        self,
        specialist_id: str,
        arch_name: str,
        model_obj: Any,
        config: dict[str, Any],
        preprocessor: dict[str, Any],
        calibrators: dict[str, Any],
    ):
        self.specialist_id = specialist_id
        self.spec = SPECIALIST_SPECS[specialist_id]
        self.arch_name = arch_name
        self.model_obj = model_obj
        self.config = config
        self.preprocessor = preprocessor
        self.calibrators = calibrators

    def predict_batch(self, seq_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (reg_pred, raw_probs, calibrated_probs) from already-scaled sequences (N, L, F)."""
        if self.arch_name in ("linear_baseline", "hist_gbm_multilag"):
            reg_p, raw_p = self.model_obj.predict(seq_scaled)
        else:
            reg_mean = np.asarray(self.config["reg_mean"], dtype=np.float32)
            reg_std = np.asarray(self.config["reg_std"], dtype=np.float32)
            reg_p, raw_p = predict_pytorch_multitask(self.model_obj, seq_scaled, reg_mean, reg_std)
        cal_p = apply_calibrators(raw_p, self.spec.clf_targets, self.calibrators)
        return reg_p, raw_p, cal_p

    def compute_directional_and_risk_signals(
        self, reg_pred: np.ndarray, cal_probs: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Map specialist native predictions into standardized directional/risk/suitability scores."""
        n = len(reg_pred)
        if self.specialist_id == "SP-01":
            # Primary score blends predicted excess risk-adj return and continuation probability edge
            cont_edge = cal_probs[:, 0] - cal_probs[:, 1]
            exh = cal_probs[:, 2]
            raw_sig = 0.55 * np.tanh(reg_pred[:, 0]) + 0.45 * cont_edge
            dir_score = np.clip(raw_sig * (1.0 - 0.35 * exh), -1.0, 1.0)
            exp_ret = reg_pred[:, 1]
            conf = np.clip(np.maximum(cal_probs[:, 0], cal_probs[:, 1]) * (1.0 - 0.3 * exh), 0.0, 1.0)
            risk_est = np.full(n, 0.025, dtype=np.float32)
            suit = np.clip(1.0 - exh, 0.0, 1.0)
        elif self.specialist_id == "SP-02":
            rev_edge = cal_probs[:, 0] - cal_probs[:, 1]
            raw_sig = 0.50 * np.tanh(reg_pred[:, 0] / 0.04) + 0.50 * rev_edge
            # Penalize if predicted MAE is large
            mae_pen = np.where(raw_sig >= 0, reg_pred[:, 1], reg_pred[:, 2])
            dir_score = np.clip(raw_sig, -1.0, 1.0)
            exp_ret = reg_pred[:, 0]
            conf = np.clip(np.maximum(cal_probs[:, 0], cal_probs[:, 1]), 0.0, 1.0)
            risk_est = np.clip(mae_pen, 0.0, 0.50)
            suit = np.clip(1.0 - mae_pen / 0.10, 0.0, 1.0)
        elif self.specialist_id == "SP-03":
            trend_edge = cal_probs[:, 0] - cal_probs[:, 1]
            det = cal_probs[:, 2]
            raw_sig = 0.55 * np.tanh(reg_pred[:, 0]) + 0.45 * trend_edge
            dir_score = np.clip(raw_sig * (1.0 - 0.40 * det), -1.0, 1.0)
            exp_ret = reg_pred[:, 1]
            conf = np.clip(np.maximum(cal_probs[:, 0], cal_probs[:, 1]) * (1.0 - 0.35 * det), 0.0, 1.0)
            risk_est = np.clip(det * 0.08, 0.0, 0.50)
            suit = np.clip(1.0 - det, 0.0, 1.0)
        elif self.specialist_id == "SP-04":
            brk_edge = cal_probs[:, 0] - cal_probs[:, 1]
            false_risk = cal_probs[:, 2]
            vol_exp = cal_probs[:, 3]
            raw_sig = 0.45 * np.tanh(reg_pred[:, 0] / 0.05) + 0.55 * brk_edge
            dir_score = np.clip(raw_sig * (1.0 - 0.45 * false_risk) * (0.7 + 0.3 * vol_exp), -1.0, 1.0)
            exp_ret = reg_pred[:, 0]
            conf = np.clip(np.maximum(cal_probs[:, 0], cal_probs[:, 1]) * (1.0 - 0.4 * false_risk), 0.0, 1.0)
            risk_est = np.clip(reg_pred[:, 2], 0.0, 0.50)
            suit = np.clip(1.0 - false_risk, 0.0, 1.0)
        else:
            # SP-05 STRICTLY NON-DIRECTIONAL RISK SPECIALIST
            dir_score = np.zeros(n, dtype=np.float32)
            exp_ret = None
            downside_risk = np.clip(reg_pred[:, 0], 0.0, 0.50)
            fwd_rv = np.clip(reg_pred[:, 1], 0.0, 3.0)
            suit_reg = np.clip(reg_pred[:, 2], 0.0, 1.0)
            p_tail = cal_probs[:, 0]
            p_hvol = cal_probs[:, 1]
            conf = np.clip(np.maximum(p_tail, 1.0 - p_tail), 0.0, 1.0)
            risk_est = downside_risk
            suit = np.clip(0.5 * suit_reg + 0.5 * (1.0 - p_tail) * (1.0 - 0.3 * p_hvol), 0.0, 1.0)

        p_clipped = np.clip(cal_probs, 1e-6, 1.0 - 1e-6)
        bin_ent = -np.mean(p_clipped * np.log(p_clipped) + (1.0 - p_clipped) * np.log(1.0 - p_clipped), axis=1) / np.log(2.0)

        return {
            "directional_score": np.asarray(dir_score, dtype=np.float32),
            "expected_return": None if exp_ret is None else np.asarray(exp_ret, dtype=np.float32),
            "confidence": np.asarray(conf, dtype=np.float32),
            "risk_estimate": np.asarray(risk_est, dtype=np.float32),
            "uncertainty": np.asarray(np.clip(bin_ent, 0.0, 1.0), dtype=np.float32),
            "trade_suitability": np.asarray(suit, dtype=np.float32),
        }

    def predict_from_ohlcv(self, symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame) -> V2PredictionOutput:
        """Causal single-bar inference from raw/adjusted OHLCV DataFrames (minimum 280+30 bars)."""
        seq_len = int(self.config.get("seq_len", 30))
        d = stock_df.copy()
        d.columns = [c.lower() for c in d.columns]
        if "date" not in d.columns:
            d["date"] = d.index
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d = d.sort_values("date").reset_index(drop=True)

        if "adj_close" not in d.columns:
            d["adj_close"] = d["close"]
        factor = d["adj_close"] / d["close"]
        for col in ["open", "high", "low"]:
            if f"adj_{col}" not in d.columns:
                d[f"adj_{col}"] = d[col] * factor
        if "adj_volume" not in d.columns:
            d["adj_volume"] = d["volume"]

        b = bench_df.copy()
        b.columns = [c.lower() for c in b.columns]
        if "date" in b.columns:
            b = b.set_index(pd.to_datetime(b["date"]).dt.normalize())
        else:
            b.index = pd.to_datetime(b.index).normalize()
        if "adj_close" not in b.columns:
            b["adj_close"] = b["close"]
        if "adj_open" not in b.columns:
            b["adj_open"] = b["open"] * (b["adj_close"] / b["close"])

        bf = build_benchmark_context_features(b)
        feats = build_all_v2_features(d, bf)
        ts_str = str(pd.Timestamp(d["date"].iloc[-1]).date())

        if len(feats) < seq_len:
            return V2PredictionOutput(
                specialist_id=self.specialist_id,
                model_version=self.VERSION,
                feature_version=self.FEATURE_VERSION,
                symbol=symbol,
                timestamp=ts_str,
                role=self.spec.role,
                data_quality_status="INSUFFICIENT_HISTORY",
                native_regression={},
                native_probabilities={},
                directional_score=0.0,
                expected_return=None,
                confidence=0.0,
                risk_estimate=1.0,
                uncertainty=1.0,
                trade_suitability=0.0,
            )

        raw_seq = feats[self.spec.feature_columns].iloc[-seq_len:].to_numpy(dtype=np.float32)
        scaled_seq = apply_preprocessor(raw_seq, self.preprocessor)[None, :, :]
        reg_p, _, cal_p = self.predict_batch(scaled_seq)
        mapped = self.compute_directional_and_risk_signals(reg_p, cal_p)

        return V2PredictionOutput(
            specialist_id=self.specialist_id,
            model_version=self.VERSION,
            feature_version=self.FEATURE_VERSION,
            symbol=symbol,
            timestamp=ts_str,
            role=self.spec.role,
            data_quality_status="OK",
            native_regression={n: float(reg_p[0, i]) for i, n in enumerate(self.spec.reg_targets)},
            native_probabilities={n: float(cal_p[0, i]) for i, n in enumerate(self.spec.clf_targets)},
            directional_score=float(mapped["directional_score"][0]),
            expected_return=None if mapped["expected_return"] is None else float(mapped["expected_return"][0]),
            confidence=float(mapped["confidence"][0]),
            risk_estimate=float(mapped["risk_estimate"][0]),
            uncertainty=float(mapped["uncertainty"][0]),
            trade_suitability=float(mapped["trade_suitability"][0]),
        )

    def save(self, out_dir: Path) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        hashes = {}
        if self.arch_name in ("linear_baseline", "hist_gbm_multilag"):
            m_path = out_dir / "model_v2.pkl"
            with open(m_path, "wb") as f:
                pickle.dump(self.model_obj, f)
            hashes["model"] = sha256_bytes_file(m_path)
        else:
            m_path = out_dir / "model_v2.pt"
            bundle = {
                "format_version": 2,
                "specialist_id": self.specialist_id,
                "arch_name": self.arch_name,
                "state_dict": {k: v.detach().cpu() for k, v in self.model_obj.state_dict().items()},
                "model_kwargs": self.config["model_kwargs"],
                "n_features": len(self.spec.feature_columns),
                "n_reg": len(self.spec.reg_targets),
                "n_clf": len(self.spec.clf_targets),
            }
            torch.save(bundle, m_path)
            hashes["model"] = sha256_bytes_file(m_path)

        pre_path = out_dir / "preprocessing_v2.pkl"
        with open(pre_path, "wb") as f:
            pickle.dump(self.preprocessor, f)
        hashes["preprocessing"] = sha256_bytes_file(pre_path)

        cal_path = out_dir / "calibrators_v2.pkl"
        with open(cal_path, "wb") as f:
            pickle.dump(self.calibrators, f)
        hashes["calibrators"] = sha256_bytes_file(cal_path)

        cfg_path = out_dir / "config_v2.json"
        cfg_path.write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        hashes["config"] = sha256_bytes_file(cfg_path)

        manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "specialist_id": self.specialist_id,
            "arch_name": self.arch_name,
            "sha256": hashes,
        }
        (out_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return hashes

    @classmethod
    def load(cls, model_dir: Path) -> "SpecialistV2Model":
        cfg = json.loads((model_dir / "config_v2.json").read_text(encoding="utf-8"))
        with open(model_dir / "preprocessing_v2.pkl", "rb") as f:
            pre = pickle.load(f)
        with open(model_dir / "calibrators_v2.pkl", "rb") as f:
            cal = pickle.load(f)
        arch = cfg["arch_name"]
        if arch in ("linear_baseline", "hist_gbm_multilag"):
            with open(model_dir / "model_v2.pkl", "rb") as f:
                m_obj = pickle.load(f)
        else:
            bundle = torch.load(model_dir / "model_v2.pt", map_location="cpu", weights_only=True)
            m_obj = build_torch_net(
                bundle["arch_name"],
                bundle["n_features"],
                bundle["n_reg"],
                bundle["n_clf"],
                bundle["model_kwargs"],
            )
            m_obj.load_state_dict(bundle["state_dict"])
            m_obj.eval()
        return cls(cfg["specialist_id"], arch, m_obj, cfg, pre, cal)
