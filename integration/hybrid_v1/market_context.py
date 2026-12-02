"""Causal Shared Market Context builder aligned with ML Phase 1 regime definitions."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd

from .schemas import DataQualityStatus, SharedMarketContext


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


class MarketContextBuilder:
    """Computes strictly causal market-level (NIFTY 50) and stock-level regimes at bar t."""

    @staticmethod
    def _classify_market_direction(r20: float, r60: float, e20: float, e50: float) -> str:
        if any(pd.isna(x) for x in (r20, r60, e20, e50)):
            return "Transition"
        if r20 > 0.02 and r60 > 0.02 and e20 > e50:
            return "Bullish"
        if r20 < -0.02 and r60 < -0.02 and e20 < e50:
            return "Bearish"
        if abs(r20) <= 0.02 and abs(r60) <= 0.04:
            return "Sideways"
        return "Transition"

    @staticmethod
    def _classify_composite(d: str, vol_pct: float) -> str:
        if d == "Transition":
            return "Transition / unstable"
        if d == "Sideways":
            return "Sideways"
        high = (not pd.isna(vol_pct)) and (vol_pct > 0.50)
        if d == "Bullish":
            return "Bull / high vol" if high else "Bull / low vol"
        if d == "Bearish":
            return "Bear / high vol" if high else "Bear / low vol"
        return "Transition / unstable"

    def build(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None,
        liquidity_tier: str = "Medium",
    ) -> SharedMarketContext:
        if stock_df is None or stock_df.empty:
            raise ValueError(f"{symbol}: empty stock_df")

        # Normalize column names
        cols_map = {c.lower(): c for c in stock_df.columns}
        c_col = cols_map.get("adj_close") or cols_map.get("close")
        h_col = cols_map.get("high")
        l_col = cols_map.get("low")
        v_col = cols_map.get("volume")
        ts_raw = stock_df.index[-1] if "timestamp" not in cols_map else stock_df[cols_map["timestamp"]].iloc[-1]
        ts = pd.Timestamp(ts_raw).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        c = pd.to_numeric(stock_df[c_col], errors="coerce").astype(float)
        h = pd.to_numeric(stock_df[h_col], errors="coerce").astype(float)
        l = pd.to_numeric(stock_df[l_col], errors="coerce").astype(float)
        last_close = float(c.iloc[-1])

        # Check stale bars (identical close at tail)
        stale_bars = 0
        if len(c) >= 2:
            diffs = c.diff().iloc[-10:]
            stale_bars = int((diffs == 0).sum())

        dq = DataQualityStatus.OK
        if not np.isfinite(last_close) or last_close <= 0:
            dq = DataQualityStatus.INVALID_DATA
        elif len(stock_df) < 60:
            dq = DataQualityStatus.INSUFFICIENT_HISTORY

        # Market-level regime (benchmark)
        mkt_dir, mkt_vol, comp_reg = "Transition", "Medium", "Transition / unstable"
        if benchmark_df is not None and len(benchmark_df) >= 60:
            b_cols = {col.lower(): col for col in benchmark_df.columns}
            bc = pd.to_numeric(benchmark_df[b_cols.get("close")], errors="coerce").astype(float)
            r20 = float(bc.iloc[-1] / bc.iloc[-21] - 1.0) if len(bc) > 20 else np.nan
            r60 = float(bc.iloc[-1] / bc.iloc[-61] - 1.0) if len(bc) > 60 else np.nan
            e20 = float(bc.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1])
            e50 = float(bc.ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1])
            mkt_dir = self._classify_market_direction(r20, r60, e20, e50)

            rv20_s = np.log(bc).diff().rolling(20).std() * np.sqrt(252.0)
            rv_tail = rv20_s.dropna().iloc[-252:]
            if len(rv_tail) > 10:
                vpct = float(np.mean(rv_tail.iloc[:-1].values <= rv_tail.iloc[-1]))
                mkt_vol = "Low" if vpct < 0.33 else ("High" if vpct > 0.67 else "Medium")
            else:
                vpct = 0.5
            comp_reg = self._classify_composite(mkt_dir, vpct)

        # Stock-level trend & behaviour
        trend_str = "Weak trend"
        behav = "Unstable / transition"
        atr_pct_val, rv20_val = None, None
        if len(c) >= 30:
            prev_c = c.shift(1)
            tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
            atr14 = _wilder(tr, 14)
            atr5 = _wilder(tr, 5)
            atr20 = _wilder(tr, 20)
            up, dn = h.diff(), -l.diff()
            pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
            mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
            pdi = 100.0 * _wilder(pdm, 14) / atr14
            mdi = 100.0 * _wilder(mdm, 14) / atr14
            dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
            adx_val = float(_wilder(dx, 14).iloc[-1])
            path20 = c.diff().abs().rolling(20).sum().iloc[-1]
            er_val = float(abs(c.iloc[-1] - c.iloc[-21]) / path20) if path20 and path20 > 0 else np.nan
            ret1 = c.pct_change()
            ac1 = float(ret1.rolling(20).corr(ret1.shift(1)).iloc[-1])
            ar = float(atr5.iloc[-1] / atr20.iloc[-1]) if atr20.iloc[-1] > 0 else np.nan
            hp = float(h.shift(1).rolling(20).max().iloc[-1])
            lp = float(l.shift(1).rolling(20).min().iloc[-1])

            if np.isfinite(adx_val) and np.isfinite(er_val):
                if adx_val >= 25.0 and er_val >= 0.35:
                    trend_str = "Strong trend"
                elif adx_val < 18.0 and er_val < 0.25:
                    trend_str = "No meaningful trend"

            if np.isfinite(ar) and np.isfinite(ac1) and np.isfinite(adx_val):
                if ar >= 1.20 and (last_close >= hp or last_close <= lp):
                    behav = "Breakout / expansion"
                elif ac1 > 0.05 and adx_val >= 22.0:
                    behav = "Trending"
                elif ac1 < -0.05 and adx_val < 22.0:
                    behav = "Mean-reverting"

            if np.isfinite(atr14.iloc[-1]) and last_close > 0:
                atr_pct_val = float(atr14.iloc[-1] / last_close)
            rv_s = np.log(c).diff().rolling(20).std().iloc[-1] * np.sqrt(252.0)
            if np.isfinite(rv_s):
                rv20_val = float(rv_s)

        return SharedMarketContext(
            symbol=symbol,
            timestamp=ts,
            market_direction=mkt_dir,
            market_volatility=mkt_vol,
            composite_regime=comp_reg,
            is_transition=(mkt_dir == "Transition"),
            trend_strength=trend_str,
            price_behaviour=behav,
            liquidity_tier=liquidity_tier,
            last_close=max(last_close, 1e-6),
            atr_pct=atr_pct_val,
            rv_20=rv20_val,
            data_quality_status=dq,
            n_bars=len(stock_df),
            stale_bars=stale_bars,
        )
