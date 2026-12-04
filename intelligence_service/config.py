"""Configuration for STRATYN Python Intelligence Service (Paper-Trading Only)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class IntelConfig:
    host: str
    port: int
    database_url: str | None
    redis_url: str | None
    market_lab_url: str
    paper_trading_only: bool
    stock_parquet: Path
    bench_parquet: Path
    tredye_url: str = "http://127.0.0.1:4600"
    redis_quote_ttl_seconds: int = 300
    redis_health_ttl_seconds: int = 30
    redis_context_ttl_seconds: int = 300
    log_level: str = "INFO"

    def __repr__(self) -> str:
        return (
            f"IntelConfig(host={self.host!r}, port={self.port}, "
            f"database_url={'[REDACTED]' if self.database_url else None!r}, "
            f"redis_url={self.redis_url!r}, market_lab_url={self.market_lab_url!r}, "
            f"paper_trading_only={self.paper_trading_only})"
        )

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "IntelConfig":
        if env_file is not None:
            _load_env_file(Path(env_file))
        else:
            default_env = Path(__file__).resolve().parents[1] / ".env"
            _load_env_file(default_env)

        paper_raw = os.getenv("PAPER_TRADING_ONLY", "true").strip().lower()
        if paper_raw in ("false", "0", "no"):
            raise ValueError("Safety violation: PAPER_TRADING_ONLY must be true")
        if paper_raw not in ("true", "1", "yes"):
            raise ValueError(f"Invalid PAPER_TRADING_ONLY value: {paper_raw!r}")

        root = Path(__file__).resolve().parents[1]
        db_url = os.getenv("DATABASE_URL") or None
        redis_url = os.getenv("REDIS_URL") or None

        return cls(
            host=os.getenv("PYTHON_INTEL_HOST", "127.0.0.1"),
            port=int(os.getenv("PYTHON_INTEL_PORT", "8100")),
            database_url=db_url,
            redis_url=redis_url,
            market_lab_url=os.getenv("MARKET_LAB_URL", "http://127.0.0.1:8810"),
            tredye_url=os.getenv("TREDYE_URL", "http://127.0.0.1:4600"),
            paper_trading_only=True,
            stock_parquet=Path(
                os.getenv(
                    "STRATYN_STOCK_PARQUET",
                    str(root / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet"),
                )
            ),
            bench_parquet=Path(
                os.getenv(
                    "STRATYN_BENCH_PARQUET",
                    str(root / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet"),
                )
            ),
            redis_quote_ttl_seconds=int(os.getenv("REDIS_QUOTE_TTL_SECONDS", "300")),
            redis_health_ttl_seconds=int(os.getenv("REDIS_HEALTH_TTL_SECONDS", "30")),
            redis_context_ttl_seconds=int(os.getenv("REDIS_CONTEXT_TTL_SECONDS", "300")),
            log_level=os.getenv("INTEL_LOG_LEVEL", "INFO"),
        )
