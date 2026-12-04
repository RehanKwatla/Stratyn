# E6 — Market Regime and Adaptive Selection Research

- **Causality:** `regime_mkt_dir` and `regime_vol` (`trained_agents_v2/common/features.py:333-345`) are strictly causal.
- **Regime Asymmetry (C3.4 + E1/E2):**
  - `Transition` (`n=2,910`) and `vol:Medium` (`n=2,130`) regimes on `test` are broadly negative across directional specialists, whereas `vol:High` (`n=2,370`) and `Sideways` (`n=1,980`) are positive for `QP-02`, `SP-02`, and `SP-03`.
  - Fixed specialist pools (`CandA`) suffer in `Transition`/`Medium` vol, whereas **risk-aware gating (`SP-05` high-vol/suitability filter, `CandE`)** and **unanimous consensus (`CandA_Unanimous`)** preserve capital without overfitting arbitrary per-regime thresholds.
- **Recommendation:** Use `SP-05` continuous risk context + causal regime features inside the selector observation rather than hardcoding brittle regime-specific specialist switches.
