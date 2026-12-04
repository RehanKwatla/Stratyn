# G1 — Market Lab Integration Audit

Audited `D:\market-lab-audit` (`app.py`, `lab/swing.py`, `lab/swing_live.py`, `lab/industries.py`, `lab/research.py`, `sm/structure.py`, `sm/smc.py`):
- **Swing Lab (`lab/swing.py`):** 23 daily `1d` long-only swing strategies in `STRATS` (`20` `trend`, `3` `mr`: `RSI(2) dip`, `3 down days in uptrend`, `Close under lower Bollinger`), each returning `(signal_bool_array, stop_price_array)`. Native horizon is `exit_driven` (`EXITS = ["trail3", "ema20", "rr2_20", "rr3_40", "time5", "time10", "mr5"]`), with **no** native confidence or expected-return outputs.
- **Smart Money (`sm/structure.py`):** `swings(df, n=3)` explicitly records `confirmed_at = df.index[i + n]`. Exposing pivots at `time` without filtering by `confirmed_at <= as_of` would leak `3` future bars; `SmartMoneyContextAdapter` enforces `confirmed_at <= as_of`.
- **Sector Map (`lab/industries.py`):** Provides `IND` (plain-language descriptions and macro factor sensitivities for NSE basic industries).
- **Research Notes (`lab/research.py`):** Quarterly NSE filings, valuation, peer comparisons, and SWOT cached per stock (12h TTL); strictly non-directional fundamental context.
- **Market Data (`app.py`, `lab/swing_live.py`):** Daily `1d` OHLCV bars (`> 18h` cache TTL) and `/api/sm/live`, `/api/sm/quote`, `/api/tick` quote routes.
- **Status:** **PASS**
