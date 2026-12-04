"""Market-state construction for H5.3 Hybrid Strategy Orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from integration.orchestration.contracts import (
    FeatureProvenance,
    FreshnessState,
    MarketStateSnapshot,
    ensure_utc,
)
from integration.orchestration.freshness import classify_candidate_freshness


class MarketStateBuilder:
    """Constructs a validated MarketStateSnapshot from available historical, risk, and flow inputs."""

    def build(
        self,
        symbol: str,
        sym_df: pd.DataFrame | None = None,
        data_timestamp: datetime | None = None,
        as_of_utc: datetime | None = None,
        risk_assessment: Any | None = None,
        flow_context: dict[str, Any] | None = None,
    ) -> MarketStateSnapshot:
        canon = symbol.strip().upper()
        ref = ensure_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
        prov: dict[str, FeatureProvenance] = {}
        src_avail: dict[str, str] = {}

        close_val: float | None = None
        trend_val: float | None = None
        mom_val: float | None = None
        vol_liq: float | None = None

        if sym_df is not None and not sym_df.empty and "close" in sym_df.columns:
            src_avail["historical_ohlcv"] = "AVAILABLE"
            c_series = sym_df["close"].astype(float)
            close_val = float(c_series.iloc[-1])
            prov["close"] = FeatureProvenance(source="parquet_snapshot", unit="INR", timestamp_utc=data_timestamp, available=True)
            if len(c_series) >= 20:
                sma20 = float(c_series.iloc[-20:].mean())
                if sma20 > 0:
                    trend_val = round((close_val - sma20) / sma20, 6)
                c20 = float(c_series.iloc[-20])
                if c20 > 0:
                    mom_val = round((close_val - c20) / c20, 6)
            prov["trend_strength"] = FeatureProvenance(source="parquet_snapshot", unit="ratio", timestamp_utc=data_timestamp, available=trend_val is not None)
            prov["momentum"] = FeatureProvenance(source="parquet_snapshot", unit="ratio", timestamp_utc=data_timestamp, available=mom_val is not None)
            if "volume" in sym_df.columns:
                vol_liq = float(sym_df["volume"].astype(float).iloc[-1])
                prov["liquidity_volume"] = FeatureProvenance(source="parquet_snapshot", unit="shares", timestamp_utc=data_timestamp, available=True)
        else:
            src_avail["historical_ohlcv"] = "UNAVAILABLE"

        vol_fcst: float | None = None
        if risk_assessment is not None and getattr(risk_assessment, "validity", False):
            vol_fcst = getattr(risk_assessment, "volatility_forecast", None)
            src_avail["sp05_risk"] = "AVAILABLE"
            prov["volatility_forecast"] = FeatureProvenance(
                source="sp05",
                unit="annualized_vol",
                timestamp_utc=getattr(risk_assessment, "data_timestamp", None),
                available=vol_fcst is not None,
            )
        else:
            src_avail["sp05_risk"] = "UNAVAILABLE"

        ltp_val: float | None = None
        flow_cls: str | None = None
        cvd_val: float | None = None
        imb_val: float | None = None
        if flow_context and flow_context.get("freshness") in ("LIVE", "DELAYED"):
            src_avail["tredye_noti"] = str(flow_context.get("freshness"))
            metrics = flow_context.get("metrics") or {}
            ltp_val = metrics.get("ltp")
            cvd_val = metrics.get("cvd")
            imb_val = metrics.get("imbalance")
            flow_cls = flow_context.get("classification")
        else:
            src_avail["tredye_noti"] = "UNAVAILABLE"

        regime: str | None = None
        if trend_val is not None:
            if trend_val > 0.02:
                regime = "UPTREND"
            elif trend_val < -0.02:
                regime = "DOWNTREND"
            else:
                regime = "RANGE"

        freshness, _ = classify_candidate_freshness(
            data_timestamp=data_timestamp,
            as_of_utc=ref,
            max_age_seconds=86400.0 * 60.0,
            source_available=(sym_df is not None and not sym_df.empty),
            sufficient_history=(sym_df is not None and len(sym_df) >= 20),
            valid=(data_timestamp is not None),
        )

        return MarketStateSnapshot(
            symbol=canon,
            as_of_utc=ref,
            ltp=ltp_val,
            close=close_val,
            volatility_forecast=vol_fcst,
            trend_strength=trend_val,
            momentum=mom_val,
            liquidity_volume=vol_liq,
            flow_classification=flow_cls,
            cvd=cvd_val,
            imbalance=imb_val,
            regime=regime,
            data_freshness=freshness,
            source_availability=src_avail,
            feature_provenance=prov,
        )
