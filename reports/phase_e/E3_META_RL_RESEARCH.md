# E3 — Genuine Meta-RL Research

## 1. Current Architecture Assessment
STRATYN's current `MaskablePPO` is a **contextual bandit / MDP specialist selector** over a fixed `Discrete(9)` action space (`104`-dim observation). It does **not** perform fast inner-loop task adaptation, gradient-based meta-learning, or latent task inference across unseen tasks, and therefore must **not** be described as proven genuine Meta-RL.

## 2. Task Definition & Suitability Analysis
- **What constitutes a task in STRATYN?** Either (a) a market-regime/volatility-regime segment (`Bullish`, `Bearish`, `Sideways`, `Transition` × `Low`/`Medium`/`High` vol) or (b) an asset-level return/microstructure process (`symbol` cohort).
- **Approach Comparison:**

| Approach | Mechanism | Data Requirements | Complexity | Validation Burden | Suitability for STRATYN |
|---|---|---|---|---|---|
| **Contextual PPO (Current)** | Feed context + regime into MLP policy | Moderate (`eval_30`) | Low | Standard OOS | **Baseline** — sufficient if specialist pool is pruned & mask fixed |
| **Recurrent PPO (LSTM/GRU)** | Hidden state tracks recent regime/specialist performance | Moderate–High | Medium | Sequence boundary & leak checks | **Promising** — low-risk upgrade over MLP |
| **PEARL / Latent Task Inference** | Variational encoder `q(z | context_batch)` infers task embedding | High (many distinct tasks) | High | Unseen-task support/query split | **Premature** — only `30` symbols & `4` regimes |
| **RL² (Recurrent Meta-RL)** | Episode-spanning RNN receives `(s, a, r, done)` | Very high | High | Cross-task generalization | **Premature** — short `241`-day test windows |
| **MAML / Meta-Gradients** | Inner-loop gradient step on support window | Very high | Very high | Overfitting to support noise | **Not suitable** — daily equity SNR too low |

## 3. Defensible Meta-RL Experiment Specification (Future Research)
- **Task Distribution:** Disjoint symbol-regime episodes (`train_pool_300` tasks for meta-training; `unseen_100` tasks for meta-testing).
- **Support / Query:** Causal `K=20`-bar support context (`(obs, action, exec_ret_1d)`) -> frozen or inner-adapted policy evaluated on subsequent `Q=60`-bar query window.
- **Proof Criterion:** Must outperform a non-adaptive Contextual PPO and Recurrent PPO baseline on **unseen-symbol, unseen-period** query windows with statistical significance (`p < 0.05`, block-bootstrap).
