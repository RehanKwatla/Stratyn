# C3.11 Next-Generation PPO Candidate Design Proposal

*(Research proposal only — NOT implemented during C3.)*

1. **Candidate Pool:** Retain `QP-02`, `SP-02`, `SP-03`, and `NO_TRADE` as core directional/cash actions (`Discrete(4)` or `Discrete(5)` if `SP-01` passes investigation; `QP-04` restricted to optional breakout filter; exclude `QP-01`, `QP-03`, `SP-04`).
2. **Redundancy:** Dropping `QP-01` (`-0.936` mirror of `QP-02`) and `SP-04` (`0.815` collinear with `SP-03`) eliminates collinear linear-model bloat.
3. **`SP-05` & `NO_TRADE`:** Keep `SP-05` as **non-directional risk context** (and optional pre-trade risk gate, given its `+1.462` Sharpe improvement in C3.6), and keep `NO_TRADE` as a first-class action.
4. **Action Masking & Parity:** Apply the C1 causal state-dependent feasibility mask (masking flat `SELL`s while preserving long exits) during retraining, and maintain B1/B2/B4 training–serving parity.
5. **Evaluation & Market Lab Integration:** Use a fresh post-`2026-10-23` holdout (since `2025-10-21..2026-10-23` is already exposed), expand beyond `eval_30` to reduce survivorship/cohort bias, and require any of Market Lab's 23 swing strategies to pass the same C3.2–C3.9 signal-quality, cost, and LOO gates before entering PPO.
