"""NSE Equity Universe Manager (discovery, validation, normalization, non-destructive DB upsert)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

EXPECTED_NSE_EQ_COUNT = 2766


@dataclass(frozen=True)
class InstrumentRecord:
    symbol_id: str
    instrument_key: str
    exchange_token: str | None
    name: str
    isin: str | None
    lot_size: int
    is_fo: bool = False
    rest_supported: bool = True


@dataclass
class UniverseImportReport:
    total_discovered: int
    valid: int
    inserted: int
    updated: int
    duplicate: int
    rejected: int
    deactivated: int
    records: list[InstrumentRecord]


class NSEUniverseManager:
    """Discovers and persists NSE_EQ / EQ instruments from a configurable master file."""

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine

    @staticmethod
    def load_fo_symbols(snapshot_path: Path | None) -> set[str]:
        if snapshot_path is None or not Path(snapshot_path).exists():
            return set()
        raw = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        stocks = raw.get("orderflow", {}).get("stocks", [])
        return {
            str(s["symbol"]).strip().upper()
            for s in stocks
            if isinstance(s, dict) and s.get("symbol")
        }

    def discover_from_file(
        self,
        master_path: Path,
        fo_symbols: set[str] | None = None,
        expected_count: int | None = EXPECTED_NSE_EQ_COUNT,
    ) -> UniverseImportReport:
        raw = json.loads(Path(master_path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
            items = raw["entries"]
            pre_filtered = True
        elif isinstance(raw, list):
            items = raw
            pre_filtered = False
        else:
            raise ValueError(f"Unsupported instrument master format in {master_path}")

        fo_set = {s.strip().upper() for s in (fo_symbols or set()) if s and s.strip()}
        seen: set[str] = set()
        records: list[InstrumentRecord] = []
        duplicate = 0
        rejected = 0
        total_discovered = len(items)

        for item in items:
            if not isinstance(item, dict):
                rejected += 1
                continue

            # Filter NSE_EQ / EQ when raw segment/instrument_type fields are present
            segment = item.get("segment")
            inst_type = item.get("instrument_type")
            if segment is not None or inst_type is not None:
                if segment != "NSE_EQ" or inst_type != "EQ":
                    continue
            elif not pre_filtered:
                continue

            raw_sym = item.get("sym") or item.get("trading_symbol") or item.get("symbol")
            raw_key = item.get("key") or item.get("instrument_key")
            if not raw_sym or not raw_key:
                rejected += 1
                continue

            sym = str(raw_sym).strip().upper()
            key = str(raw_key).strip()
            if not sym or not key:
                rejected += 1
                continue

            if sym in seen:
                duplicate += 1
                continue
            seen.add(sym)

            lot_raw = item.get("lotSize") if item.get("lotSize") is not None else item.get("lot_size", 1)
            try:
                lot_size = max(1, int(lot_raw))
            except (TypeError, ValueError):
                lot_size = 1

            exch_tok = item.get("exchangeToken") or item.get("exchange_token")
            isin = item.get("isin")
            name = str(item.get("name") or sym).strip()

            records.append(
                InstrumentRecord(
                    symbol_id=sym,
                    instrument_key=key,
                    exchange_token=str(exch_tok).strip() if exch_tok else None,
                    name=name,
                    isin=str(isin).strip() if isin else None,
                    lot_size=lot_size,
                    is_fo=(sym in fo_set),
                    rest_supported=key.startswith("NSE_EQ|"),
                )
            )

        if expected_count is not None and len(records) != expected_count:
            raise ValueError(
                f"NSE universe count mismatch: expected {expected_count}, discovered {len(records)} valid NSE_EQ/EQ records"
            )

        return UniverseImportReport(
            total_discovered=total_discovered,
            valid=len(records),
            inserted=0,
            updated=0,
            duplicate=duplicate,
            rejected=rejected,
            deactivated=0,
            records=records,
        )

    def sync_to_db(
        self,
        report: UniverseImportReport,
        deactivate_missing: bool = False,
    ) -> UniverseImportReport:
        if self._engine is None:
            raise RuntimeError("TimescaleDB engine is required for sync_to_db")

        now_utc = datetime.now(timezone.utc)
        inserted = 0
        updated = 0
        deactivated = 0

        with self._engine.begin() as conn:
            existing_rows = conn.execute(
                text("SELECT symbol_id FROM nse_universe_registry")
            ).fetchall()
            existing_reg = {row[0] for row in existing_rows}

            inst_params = [{"symbol_id": r.symbol_id} for r in report.records]
            if inst_params:
                conn.execute(
                    text(
                        """
                        INSERT INTO instruments (symbol_id, exchange, adjustment_basis)
                        VALUES (:symbol_id, 'NSE', 'adjusted')
                        ON CONFLICT (symbol_id) DO NOTHING
                        """
                    ),
                    inst_params,
                )

            reg_params: list[dict[str, Any]] = []
            active_symbols: list[str] = []
            for r in report.records:
                active_symbols.append(r.symbol_id)
                if r.symbol_id in existing_reg:
                    updated += 1
                else:
                    inserted += 1
                reg_params.append(
                    {
                        "symbol_id": r.symbol_id,
                        "instrument_key": r.instrument_key,
                        "exchange_token": r.exchange_token,
                        "isin": r.isin,
                        "lot_size": r.lot_size,
                        "is_fo": r.is_fo,
                        "feed_tier": "UNAVAILABLE",
                        "freshness_status": "UNAVAILABLE",
                        "updated_at_utc": now_utc,
                    }
                )

            if reg_params:
                conn.execute(
                    text(
                        """
                        INSERT INTO nse_universe_registry (
                            symbol_id, instrument_key, exchange_token, isin, lot_size, is_fo,
                            is_active, feed_tier, freshness_status, updated_at_utc
                        )
                        VALUES (
                            :symbol_id, :instrument_key, :exchange_token, :isin, :lot_size, :is_fo,
                            TRUE, :feed_tier, :freshness_status, :updated_at_utc
                        )
                        ON CONFLICT (symbol_id) DO UPDATE SET
                            instrument_key = EXCLUDED.instrument_key,
                            exchange_token = EXCLUDED.exchange_token,
                            isin = EXCLUDED.isin,
                            lot_size = EXCLUDED.lot_size,
                            is_fo = EXCLUDED.is_fo,
                            is_active = TRUE,
                            updated_at_utc = EXCLUDED.updated_at_utc
                        """
                    ),
                    reg_params,
                )

            if deactivate_missing and active_symbols:
                missing_syms = sorted(existing_reg - set(active_symbols))
                if missing_syms:
                    conn.execute(
                        text(
                            """
                            UPDATE nse_universe_registry
                            SET is_active = FALSE, feed_tier = 'UNAVAILABLE', updated_at_utc = :now_utc
                            WHERE symbol_id = ANY(:missing_syms)
                            """
                        ),
                        {"missing_syms": missing_syms, "now_utc": now_utc},
                    )
                    deactivated = len(missing_syms)

        return UniverseImportReport(
            total_discovered=report.total_discovered,
            valid=report.valid,
            inserted=inserted,
            updated=updated,
            duplicate=report.duplicate,
            rejected=report.rejected,
            deactivated=deactivated,
            records=report.records,
        )
