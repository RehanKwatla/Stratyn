# B6 Action Feasibility & Masking Report

## 1. Current vs. Proposed State-Dependent Feasibility Mask
- **Current `HybridStrategySelectorEnv.action_masks()`:** Checks only `{k}_valid == 1` (and `NO_TRADE = True`). Does not check `allow_short_selling` when flat.
- **Proposed Minimal Correction (NOT applied, requires explicit approval):**
  When `current_weight <= 1e-6` (flat) and `not allow_short_selling`: mask out specialist `i` if `{k}_proposed_dir < 0`. When `current_weight > 1e-6` (holding long): keep `{k}_proposed_dir < 0` **unmasked** so valid exit signals remain available.

## 2. Historical Test-Split Mask Comparison (`57,840` expert slots = `7,230` steps × `8` specialists)
- `old_valid`: `57,840` (`100%` of specialist slots valid in `test`)
- `masked_short_when_flat`: `16,235` slots (`28.07%`) would be masked when flat (`new_valid_when_flat = 41,605`)
- `preserved_exits_when_holding`: All `16,235` (`100%`) remain available when holding a long position (**0 valid exits lost**).
- **Note:** Changing `action_masks()` on an already-trained frozen PPO checkpoint alters its action distribution out-of-distribution; therefore, it is proposed for future retraining/evaluation only with explicit approval.
