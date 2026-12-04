"""G4 Market Lab Isolated Adapters (23 Swing Strategies, Sector Map, Causal Smart Money, Research)."""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from integration.candidate_contract import CandidateSignal
from integration.market_data import normalize_ist_to_utc

MARKET_LAB_ROOT = Path(r"D:\market-lab-audit")


def _load_ml_module(mod_name: str, file_path: Path) -> Any:
    import importlib
    if str(MARKET_LAB_ROOT) not in sys.path:
        sys.path.insert(0, str(MARKET_LAB_ROOT))
    rel = file_path.relative_to(MARKET_LAB_ROOT).with_suffix("")
    dotted = ".".join(rel.parts)
    return importlib.import_module(dotted)


class SwingCandidateAdapter:
    """Wraps all 23 D:\\market-lab-audit\\lab\\swing.py strategies individually into CandidateSignal."""

    def __init__(self, ml_root: Path = MARKET_LAB_ROOT) -> None:
        self.ml_root = Path(ml_root)
        self._swing_mod: Any = None
        self._load_error: str | None = None
        try:
            self._swing_mod = _load_ml_module("market_lab_swing", self.ml_root / "lab" / "swing.py")
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"

    @property
    def strategy_names(self) -> list[str]:
        if self._swing_mod is None:
            return []
        return list(self._swing_mod.STRATS.keys())

    def generate(
        self,
        symbol: str,
        sym_df: pd.DataFrame,
        nifty_df: pd.DataFrame,
        strategy_filter: list[str] | None = None,
    ) -> list[CandidateSignal]:
        now_utc = datetime.now(timezone.utc)
        if self._swing_mod is None:
            return [
                CandidateSignal(
                    candidate_id=f"market_lab:unavailable:{symbol}:{int(now_utc.timestamp())}",
                    source_type="market_lab",
                    strategy_id="MARKET_LAB_SWING_UNAVAILABLE",
                    model_version="unavailable",
                    symbol=symbol,
                    signal_timestamp=now_utc,
                    data_timestamp=now_utc,
                    direction=0,
                    prediction_horizon="exit_driven",
                    validity=False,
                    provenance=f"market_lab:{self._load_error}",
                    evaluation_status="UNVALUATED",
                )
            ]

        w = sym_df.copy()
        w.columns = [c.lower() for c in w.columns]
        if "date" in w.columns:
            w = w.set_index(pd.to_datetime(w["date"]))
        w = w.sort_index()

        n_df = nifty_df.copy()
        n_df.columns = [c.lower() for c in n_df.columns]
        if "date" in n_df.columns:
            n_df = n_df.set_index(pd.to_datetime(n_df["date"]))
        n_df = n_df.sort_index()

        data_ts = normalize_ist_to_utc(w.index[-1]) if len(w) else now_utc
        sig_ts = max(now_utc, data_ts)
        names = strategy_filter or self.strategy_names
        out: list[CandidateSignal] = []

        if len(w) < 260 or len(n_df) < 260:
            for name in names:
                out.append(
                    CandidateSignal(
                        candidate_id=f"market_lab:{name}:{symbol}:{int(data_ts.timestamp())}",
                        source_type="market_lab",
                        strategy_id=name,
                        model_version="swing_v1",
                        symbol=symbol,
                        signal_timestamp=sig_ts,
                        data_timestamp=data_ts,
                        direction=0,
                        prediction_horizon="exit_driven",
                        validity=False,
                        provenance="market_lab:lab/swing.py:insufficient_history",
                        evaluation_status="UNVALUATED",
                    )
                )
            return out

        c_n = n_df["close"].astype(float)
        nifty_t = pd.DataFrame(
            {
                "c": c_n.values,
                "sma200": c_n.rolling(200).mean().values,
                "roc63": c_n.pct_change(63).values * 100.0,
            },
            index=[x.date() for x in n_df.index],
        )
        nifty_t = nifty_t[~nifty_t.index.duplicated(keep="last")]
        feats = self._swing_mod.features(w, nifty_t)
        for name in names:
            entry = self._swing_mod.STRATS.get(name)
            if entry is None:
                out.append(
                    CandidateSignal(
                        candidate_id=f"market_lab:{name}:{symbol}:{int(data_ts.timestamp())}",
                        source_type="market_lab",
                        strategy_id=name,
                        model_version="missing",
                        symbol=symbol,
                        signal_timestamp=sig_ts,
                        data_timestamp=data_ts,
                        direction=0,
                        prediction_horizon="exit_driven",
                        validity=False,
                        provenance="market_lab:strategy_not_found",
                        evaluation_status="UNVALUATED",
                    )
                )
                continue
            try:
                fn = entry[0] if isinstance(entry, tuple) else entry
                sig_arr, stop_arr = fn(feats)
                last_sig = bool(sig_arr[-1])
                last_stop = float(stop_arr[-1]) if last_sig and np.isfinite(stop_arr[-1]) and stop_arr[-1] > 0 else None
                out.append(
                    CandidateSignal(
                        candidate_id=f"market_lab:{name}:{symbol}:{int(data_ts.timestamp())}",
                        source_type="market_lab",
                        strategy_id=name,
                        model_version="swing_v1",
                        symbol=symbol,
                        signal_timestamp=sig_ts,
                        data_timestamp=data_ts,
                        direction=1 if last_sig else 0,
                        prediction_horizon="exit_driven",
                        validity=True,
                        provenance="market_lab:lab/swing.py",
                        # Missing confidence & expected_return remain explicitly None!
                        confidence=None,
                        expected_return=None,
                        stop_price=last_stop,
                        evaluation_status="UNVALUATED",
                    )
                )
            except Exception as exc:
                out.append(
                    CandidateSignal(
                        candidate_id=f"market_lab:{name}:{symbol}:{int(data_ts.timestamp())}",
                        source_type="market_lab",
                        strategy_id=name,
                        model_version="swing_v1",
                        symbol=symbol,
                        signal_timestamp=sig_ts,
                        data_timestamp=data_ts,
                        direction=0,
                        prediction_horizon="exit_driven",
                        validity=False,
                        provenance=f"market_lab:error:{type(exc).__name__}",
                        evaluation_status="UNVALUATED",
                    )
                )
        return out


class SectorMapAdapter:
    """Provides stock-to-sector mapping and industry macro sensitivity from Market Lab."""

    def __init__(self, symbol_sectors: dict[str, str] | None = None, ml_root: Path = MARKET_LAB_ROOT) -> None:
        self._symbol_sectors = {k.upper(): v for k, v in (symbol_sectors or {}).items()}
        self._ind_mod: Any = None
        try:
            self._ind_mod = _load_ml_module("market_lab_industries", Path(ml_root) / "lab" / "industries.py")
        except Exception:
            self._ind_mod = None

    def get_sector_map(self) -> dict[str, str]:
        return dict(self._symbol_sectors)

    def get_industry_factors(self, sector: str) -> dict[str, Any] | None:
        if self._ind_mod is None:
            return None
        entry = self._ind_mod.IND.get(sector)
        if entry is None:
            return None
        return {"description": entry[0], "factors": entry[1]}


class SmartMoneyContextAdapter:
    """Causal Smart Money adapter: strictly filters swings(n=3) by confirmed_at <= as_of."""

    def __init__(self, ml_root: Path = MARKET_LAB_ROOT) -> None:
        self._struct_mod: Any = None
        try:
            self._struct_mod = _load_ml_module("market_lab_structure", Path(ml_root) / "sm" / "structure.py")
        except Exception:
            self._struct_mod = None

    def get_causal_swings(self, sym_df: pd.DataFrame, as_of: datetime, n: int = 3) -> pd.DataFrame:
        if self._struct_mod is None or sym_df is None or len(sym_df) < 2 * n + 1:
            return pd.DataFrame(columns=["time", "kind", "price", "confirmed_at", "label"])
        w = sym_df.copy()
        w.columns = [c.lower() for c in w.columns]
        if "date" in w.columns:
            w = w.set_index(pd.to_datetime(w["date"]))
        w = w.sort_index()
        as_of_utc = normalize_ist_to_utc(as_of)
        sw = self._struct_mod.swings(w, n=n)
        if sw.empty:
            return sw
        sw = self._struct_mod.label_swings(sw)
        # CRITICAL CAUSALITY FILTER: only pivots whose confirmed_at <= as_of_utc are known!
        conf_utc = sw["confirmed_at"].apply(normalize_ist_to_utc)
        return sw[conf_utc <= as_of_utc].reset_index(drop=True)


class ResearchContextAdapter:
    """Optional fundamental research context adapter (strictly non-directional)."""

    def __init__(self, fetcher: Any | None = None) -> None:
        self._fetcher = fetcher

    def get_context(self, symbol: str) -> dict[str, Any]:
        if self._fetcher is None:
            return {"symbol": symbol, "available": False, "source": "market_lab_research"}
        try:
            data = self._fetcher(symbol)
            return {"symbol": symbol, "available": bool(data), "data": data, "source": "market_lab_research"}
        except Exception as exc:
            return {"symbol": symbol, "available": False, "error": str(exc), "source": "market_lab_research"}
