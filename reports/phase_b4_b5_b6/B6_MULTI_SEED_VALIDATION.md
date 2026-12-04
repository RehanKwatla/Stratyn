# B6 Multi-Seed Validation Summary

Evaluated `artifacts/meta_rl/checkpoints/hybrid_main_ppo/seed_{42,123,777}/best_val_model.zip` on `Data/meta_rl/hybrid_experience_eval30.parquet` (`split="test"`, `7,230` steps across `30` symbols) preserving frozen methodology:

| Metric | Seed 42 | Seed 123 | Seed 777 (Frozen Final) |
| --- | --- | --- | --- |
| Total Steps | `7,230` | `7,230` | `7,230` |
| `APPROVED` | `2,638` (`36.5%`) | `1,577` (`21.8%`) | `1,753` (`24.2%`) |
| `REJECTED` | `4,278` (`59.2%`) | `4,099` (`56.7%`) | `3,063` (`42.4%`) |
| `HOLD_CASH` | `263` (`3.6%`) | `1,525` (`21.1%`) | `2,377` (`32.9%`) |
| `FORCED_EXIT` | `51` (`0.7%`) | `31` (`0.4%`) | `37` (`0.5%`) |
| `NO_TRADE` Selected | `29` (`0.4%`) | `112` (`1.6%`) | `6` (`0.1%`) |
| Entropy (max `3.17` bits) | `1.3936` | `1.6635` | `1.4762` |

All multi-symbol rollouts (`RELIANCE`, `TCS`, `INFY` verified in `test_b6_integration_suite.py`) maintained finite equity, non-negative cash, and exact symbol isolation.
