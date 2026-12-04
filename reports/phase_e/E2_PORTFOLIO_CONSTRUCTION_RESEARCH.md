# E2 — Portfolio Construction Research (`15 bps` one-way, equal-weight vote)

| Candidate | `val` (`n=417d`: Net Ret / Sharpe / Max DD / Exp) | `test` (`n=241d`: Net Ret / Sharpe / Max DD / CVaR5 / Trades / Exp) |
|---|---|---|
| **A:** `QP-02 + SP-02 + SP-03` (Majority) | `+10.97%` / `1.717` / `-3.16%` / `22.59%` | `-4.40%` / `-1.045` / `-8.69%` / `-0.00779` / `396` / `16.31%` |
| **B:** `QP-02 + SP-03` (Majority) | `+11.07%` / `1.826` / `-2.44%` / `20.54%` | `-1.13%` / `-0.250` / `-7.31%` / `-0.00745` / `394` / `16.67%` |
| **C:** `SP-02 + SP-03` (Majority) | `+11.93%` / `2.001` / `-2.30%` / `21.04%` | `-2.05%` / `-0.465` / `-6.65%` / `-0.00747` / `525` / `17.31%` |
| **D:** `Cand A + SP-01` (Majority) | `+13.90%` / `2.047` / `-2.88%` / `22.52%` | `-3.00%` / `-0.657` / `-8.38%` / `-0.00797` / `530` / `16.83%` |
| **E:** `Cand A + SP-05 Gate` | `+12.08%` / `1.978` / `-2.07%` / `20.80%` | `-1.85%` / `-0.560` / `-5.38%` / `-0.00494` / `281` / `15.51%` |
| **A (Unanimous Consensus)** | `+6.42%` / `1.894` / `-1.89%` / `5.58%` | **`+0.60%` / `+0.260` / `-2.82%` / `-0.00373` / `299` / `7.84%`** |

**Conclusion:** Confidence-independent unanimous agreement (`CandA_Unanimous`) and `SP-05` risk gating (`CandE`) both substantially reduce drawdown and tail risk across `val` and `test`, whereas unconstrained majority voting degrades in `test`.
