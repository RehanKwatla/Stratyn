"""Configurable Market Session Manager (Asia/Kolkata -> UTC)."""
from __future__ import annotations

from datetime import datetime, time as dtime, timezone
from zoneinfo import ZoneInfo

from integration.paper_trading.contracts import MarketSessionStatus

IST = ZoneInfo("Asia/Kolkata")


class MarketSessionManager:
    """Exchange-aware market session calendar (NSE default: 09:15-15:30 IST)."""

    def __init__(
        self,
        exchange: str = "NSE",
        holidays: set[str] | None = None,
        allow_out_of_session_paper: bool = False,
    ) -> None:
        self.exchange = exchange.upper()
        self.holidays = holidays or set()  # YYYY-MM-DD strings
        self.allow_out_of_session_paper = allow_out_of_session_paper

    def get_status(self, now_utc: datetime | None = None) -> MarketSessionStatus:
        ref_utc = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_ist = ref_utc.astimezone(IST)
        date_str = now_ist.strftime("%Y-%m-%d")

        if date_str in self.holidays:
            return MarketSessionStatus(
                exchange=self.exchange,
                state="HOLIDAY",
                is_executable=self.allow_out_of_session_paper,
                reason="CONFIGURED_EXCHANGE_HOLIDAY",
                as_of_ist=now_ist.isoformat(),
                as_of_utc=ref_utc,
            )

        if now_ist.weekday() >= 5:
            return MarketSessionStatus(
                exchange=self.exchange,
                state="CLOSED",
                is_executable=self.allow_out_of_session_paper,
                reason="WEEKEND_CLOSED",
                as_of_ist=now_ist.isoformat(),
                as_of_utc=ref_utc,
            )

        t = now_ist.time()
        if dtime(9, 0) <= t < dtime(9, 15):
            return MarketSessionStatus(
                exchange=self.exchange,
                state="PRE_MARKET",
                is_executable=self.allow_out_of_session_paper,
                reason="PRE_MARKET_SESSION",
                as_of_ist=now_ist.isoformat(),
                as_of_utc=ref_utc,
            )
        if dtime(9, 15) <= t <= dtime(15, 30):
            return MarketSessionStatus(
                exchange=self.exchange,
                state="OPEN",
                is_executable=True,
                reason="REGULAR_TRADING_SESSION",
                as_of_ist=now_ist.isoformat(),
                as_of_utc=ref_utc,
            )
        if dtime(15, 30) < t <= dtime(16, 0):
            return MarketSessionStatus(
                exchange=self.exchange,
                state="POST_MARKET",
                is_executable=self.allow_out_of_session_paper,
                reason="POST_MARKET_SESSION",
                as_of_ist=now_ist.isoformat(),
                as_of_utc=ref_utc,
            )

        return MarketSessionStatus(
            exchange=self.exchange,
            state="CLOSED",
            is_executable=self.allow_out_of_session_paper,
            reason="OUTSIDE_MARKET_HOURS",
            as_of_ist=now_ist.isoformat(),
            as_of_utc=ref_utc,
        )
