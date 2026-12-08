"""Versioned Phase H6 Paper Trading & Canonical Market Data Contracts (UTC-normalized, None-preserving)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

H6_SCHEMA_VERSION = "1.0.0"

FeedFreshness = Literal["LIVE", "DELAYED", "STALE", "UNAVAILABLE", "INVALID"]
FeedStatus = Literal["HEALTHY", "DEGRADED", "DISCONNECTED", "UNAVAILABLE"]
SessionState = Literal["OPEN", "PRE_MARKET", "POST_MARKET", "CLOSED", "HOLIDAY"]
OrderType = Literal["MARKET", "LIMIT", "STOP_LOSS", "STOP_LOSS_MARKET"]
OrderSide = Literal["BUY", "SELL"]
OrderStatus = Literal[
    "PROPOSED",
    "RISK_APPROVED",
    "REJECTED",
    "SUBMITTED",
    "OPEN",
    "PARTIALLY_FILLED",
    "FILLED",
    "CANCELLED",
    "EXPIRED",
    "FAILED",
]
EngineStatus = Literal["RUNNING", "PAUSED", "STOPPED"]

VALID_ORDER_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    "PROPOSED": {"RISK_APPROVED", "REJECTED", "FAILED"},
    "RISK_APPROVED": {"SUBMITTED", "REJECTED", "CANCELLED", "FAILED"},
    "SUBMITTED": {"OPEN", "PARTIALLY_FILLED", "FILLED", "CANCELLED", "EXPIRED", "FAILED"},
    "OPEN": {"PARTIALLY_FILLED", "FILLED", "CANCELLED", "EXPIRED", "FAILED"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "CANCELLED", "EXPIRED", "FAILED"},
    "FILLED": set(),
    "REJECTED": set(),
    "CANCELLED": set(),
    "EXPIRED": set(),
    "FAILED": set(),
}


def to_utc(dt: datetime | str | int | float) -> datetime:
    if isinstance(dt, (int, float)):
        return datetime.fromtimestamp(float(dt), tz=timezone.utc)
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    elif isinstance(dt, datetime):
        parsed = dt
    else:
        raise ValueError(f"Invalid timestamp type: {type(dt).__name__}")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class CanonicalMarketQuote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    snapshot_id: str
    symbol: str
    exchange: str = "NSE"
    ltp: float | None = None
    open_price: float | None = None
    high_price: float | None = None
    low_price: float | None = None
    prev_close: float | None = None
    volume: float | None = None
    bid_price: float | None = None
    ask_price: float | None = None
    bid_qty: float | None = None
    ask_qty: float | None = None
    exchange_event_ts_utc: datetime | None = None
    receive_ts_utc: datetime
    data_source: str = "market_lab"
    feed_status: FeedStatus = "UNAVAILABLE"
    freshness: FeedFreshness = "UNAVAILABLE"
    errors: list[str] = Field(default_factory=list)


class MarketSessionStatus(BaseModel):
    exchange: str = "NSE"
    timezone: str = "Asia/Kolkata"
    state: SessionState
    is_executable: bool
    reason: str
    as_of_ist: str
    as_of_utc: datetime


class ExecutionCostConfig(BaseModel):
    """Configurable Indian-market transaction cost & slippage model (versioned estimates)."""

    model_version: str = "indian_eq_delivery_est_2026_v1"
    effective_date: str = "2026-01-01"
    is_estimated_schedule: bool = True
    brokerage_bps: float = Field(default=0.0, ge=0.0)
    stt_bps: float = Field(default=10.0, ge=0.0)
    exchange_txn_bps: float = Field(default=0.325, ge=0.0)
    sebi_bps: float = Field(default=0.01, ge=0.0)
    stamp_duty_buy_bps: float = Field(default=1.5, ge=0.0)
    gst_on_charges_pct: float = Field(default=18.0, ge=0.0)
    conservative_spread_half_bps: float = Field(default=3.0, ge=0.0)
    base_slippage_bps: float = Field(default=5.0, ge=0.0)
    max_participation_rate: float = Field(default=0.10, gt=0.0, le=1.0)
    default_fallback_liquidity_qty: float = Field(default=10000.0, gt=0.0)


class PaperOrder(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order_id: str
    idempotency_key: str
    decision_id: str | None = None
    portfolio_id: str = "default"
    symbol: str
    exchange: str = "NSE"
    side: OrderSide
    order_type: OrderType = "MARKET"
    requested_qty: float = Field(gt=0.0)
    filled_qty: float = Field(default=0.0, ge=0.0)
    remaining_qty: float = Field(ge=0.0)
    requested_price: float | None = Field(default=None, gt=0.0)
    stop_price: float | None = Field(default=None, gt=0.0)
    avg_fill_price: float | None = None
    status: OrderStatus = "PROPOSED"
    risk_decision_ref: str | None = None
    market_data_ref: str | None = None
    rejection_reason: str | None = None
    paper_trading_only: Literal[True] = True
    created_at_utc: datetime
    updated_at_utc: datetime


class PaperFill(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fill_id: str
    order_id: str
    portfolio_id: str = "default"
    symbol: str
    side: OrderSide
    quantity: float = Field(gt=0.0)
    execution_price: float = Field(gt=0.0)
    reference_price: float = Field(gt=0.0)
    bid_price: float | None = None
    ask_price: float | None = None
    slippage_bps: float
    slippage_amount: float
    transaction_costs: float
    cost_breakdown: dict[str, float] = Field(default_factory=dict)
    execution_model_version: str
    market_data_ts_utc: datetime
    fill_ts_utc: datetime
    simulated: Literal[True] = True
    paper_trading_only: Literal[True] = True


class PaperPosition(BaseModel):
    model_config = ConfigDict(extra="ignore")

    portfolio_id: str = "default"
    symbol: str
    exchange: str = "NSE"
    side: Literal["LONG", "FLAT"] = "LONG"
    net_quantity: float = Field(ge=0.0)
    avg_entry_price: float = Field(ge=0.0)
    current_price: float | None = None
    price_freshness: FeedFreshness = "UNAVAILABLE"
    market_value: float | None = None
    unrealized_pnl: float | None = None
    realized_pnl: float = 0.0
    stop_loss: float | None = None
    target_price: float | None = None
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    entry_ts_utc: datetime
    updated_at_utc: datetime


class PaperPortfolioState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    portfolio_id: str = "default"
    paper_trading_only: Literal[True] = True
    engine_status: EngineStatus = "PAUSED"
    initial_capital: float
    available_cash: float
    reserved_cash: float = 0.0
    invested_capital: float = 0.0
    current_market_value: float | None = None
    portfolio_value: float | None = None
    realized_pnl: float = 0.0
    unrealized_pnl: float | None = None
    total_pnl: float | None = None
    portfolio_return_pct: float | None = None
    open_positions_count: int = 0
    pending_orders_count: int = 0
    last_updated_utc: datetime
    positions: list[PaperPosition] = Field(default_factory=list)
