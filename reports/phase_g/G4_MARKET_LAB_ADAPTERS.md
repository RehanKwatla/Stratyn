# G4 — Market Lab Adapters

- **Implementation:** [market_lab_adapters.py](file:///D:/06_MetaRL/integration/market_lab_adapters.py)
  - `SwingCandidateAdapter`: Individually wraps all 23 `D:\market-lab-audit\lab\swing.py` `STRATS` into `CandidateSignal` (`source_type="market_lab"`, `prediction_horizon="exit_driven"`, `confidence=None`, `expected_return=None`, `stop_price` preserved, `evaluation_status="UNVALUATED"`).
  - `SectorMapAdapter`: Wraps `lab/industries.py` (`IND`) and stock-to-sector mapping for `quant_layer` risk checks.
  - `SmartMoneyContextAdapter`: Wraps `sm/structure.py` `swings(n=3)` with strict `confirmed_at <= as_of` causal filtering.
  - `ResearchContextAdapter`: Isolated non-directional fundamental context wrapper with exception containment.
- **Tests:** `TestG72MarketLabAdapters` — all 23 strategies verified individually (`16 passed in 10.60s`), fault isolation verified — **PASS**.
