# Phase H5.1 — Meta-RL Checkpoint Compatibility Audit

**Status:** `PASS`

## 1. Inspected Checkpoints (Read-Only)

- **Protected Checkpoint:** `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip` (SHA-256: `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8`).
- **Frozen Inference Checkpoint (`meta_rl/models/final/`):** `ppo_selector_hybrid_final.zip` (seed `777`, `frozen_selector_config.json`, `context_scaler.json`).

## 2. Architecture & Space Specification

- **Algorithm / Policy:** `sb3_contrib.MaskablePPO` with `MaskableActorCriticPolicy` (`gamma = 0.99`, `lr = 0.00015`).
- **Observation Space:** `Box(-10.0, 10.0, shape=(104,), dtype=float32)` — 28 context features scaled by `context_scaler.json`, regime indicators, portfolio state, 8×7 directional expert features (`QP-01..QP-04`, `SP-01..SP-04`), and 7 SP-05 risk features.
- **Action Space (`Discrete(9)`):** `ACTION_SPACE_MAPPING` (`meta_rl/experts/schemas.py`):
  - `0..3`: `QP-01`, `QP-02`, `QP-03`, `QP-04`
  - `4..7`: `SP-01`, `SP-02`, `SP-03`, `SP-04`
  - `8`: `NO_TRADE`
- **Inference Output:** `selection_probabilities` (9-element distribution over `ACTION_SPACE_MAPPING`) + masked deterministic action `selected_expert`.

## 3. Compatibility & Integration Design

- **Compatible Subset:** The checkpoint **is compatible** as a strategy selector over `QP-01..QP-04`, `SP-01..SP-04`, and `NO_TRADE`.
- **Out-of-Scope Strategies:** `market_lab` (23 swing strategies) and `tredye_noti` are **not** in `Discrete(9)`. The Meta-RL adapter will never fabricate weights for them; instead:
  1. `MetaPolicyAdapter` queries `HybridSelectorPredictor` (or an injected policy callable) for `QP-01..QP-04`, `SP-01..SP-04`, and `NO_TRADE` when full 104-dim inputs are available.
  2. `DeterministicController` validates finite weights, bounds, and freshness, and integrates `market_lab` / `tredye_noti` through deterministic consensus + correlation-aware family weighting.
  3. Whenever `HybridSelectorPredictor` is unavailable, times out, or lacks required 104-dim history, `FallbackPolicy` deterministically takes over with `fallback_used = True` and never forces a trade.
