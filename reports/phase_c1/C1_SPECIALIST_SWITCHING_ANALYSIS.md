# C1.6 Specialist Switching and Position Ownership Analysis

## 1. Current Contract
`PortfolioState` (`meta_rl/environment/portfolio_manager.py`) is single-asset and **specialist-agnostic**. If Specialist A opens a long position, any Specialist B that later proposes `SELL` (`proposed_dir == -1`) triggers `EXIT_EXISTING_POSITION` in `DeterministicRiskController` and closes the position.

## 2. Ownership Model Comparison
| Model | Mechanism | Pros | Cons | Fit for STRATYN |
| --- | --- | --- | --- | --- |
| **1. Portfolio-level (Current)** | Any valid specialist may propose an exit. | Allows regime-appropriate exits (e.g., Momentum entry exited by Mean-Reversion/Risk specialist). | Can cause premature churn if selector switches specialists frequently. | **Best match** for single-asset `Discrete(9)` contextual selector. |
| **2. Specialist-level** | Only initiating specialist can exit. | Preserves individual specialist holding horizon. | Traps capital if initiating specialist goes flat/silent or regime shifts; requires tracking owner ID in obs/state. | Poor fit (adds state complexity and lock-in risk). |
| **3. Hybrid** | Shared portfolio, but exits require confirmation or min hold. | Reduces churn while allowing emergency exits. | Alters execution/risk semantics; requires retraining PPO. | Future research option only. |
