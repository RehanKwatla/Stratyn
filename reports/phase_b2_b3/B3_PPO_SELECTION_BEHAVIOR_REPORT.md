# B3 PPO Selection Behavior Report

## 1. Multi-Seed Test Split Evaluation (`7,230` steps = 30 symbols × 241 days)
Evaluated `artifacts/meta_rl/checkpoints/hybrid_main_ppo/seed_{42,123,777}/best_val_model.zip` deterministically across all 30 symbols in `split="test"` of `Data/meta_rl/hybrid_experience_eval30.parquet`:

| Metric | Seed 42 | Seed 123 | Seed 777 (Frozen Final) |
| --- | --- | --- | --- |
| Shannon Entropy (max `3.1699` bits) | `1.3936` bits (`44.0%`) | `1.6635` bits (`52.5%`) | `1.4762` bits (`46.6%`) |
| Action Switches (`%` of steps) | `1,222` (`16.90%`) | `1,221` (`16.89%`) | `1,354` (`18.73%`) |
| Avg / Max Consecutive Run Length | `5.91` / `79` | `5.92` / `108` | `5.34` / `66` |
| `NO_TRADE` Selected (`%`) | `29` (`0.40%`) | `112` (`1.55%`) | `6` (`0.08%`) |
| Dominant Actions | `sp_04` (`4,255`), `qp_01` (`2,299`), `qp_03` (`477`) | `sp_02` (`3,173`), `qp_01` (`2,576`), `qp_02` (`1,297`) | `qp_03` (`4,336`), `sp_01` (`1,533`), `sp_04` (`1,198`) |
| Unused / Near-Zero Specialists | `qp_04` (`0`), `sp_01` (`0`), `sp_02` (`0`), `sp_03` (`0`) | `qp_03` (`10`), `qp_04` (`2`), `sp_03` (`0`), `sp_04` (`0`) | `qp_01` (`0`), `qp_04` (`0`), `sp_02` (`0`), `sp_03` (`1`) |

## 2. Causal Counterfactuals (`hybrid_experience_eval30.parquet`)
Raw `exec_ret_1d` across splits:
- `train` (`36,450` rows): mean `+0.000907`, positive rate `48.21%`
- `val` (`11,070` rows): mean `+0.002196`, positive rate `51.01%`
- `test` (`5,790` rows): mean `+0.000172`, positive rate `48.58%`

On `test`, `sp_03` (`long_mean_ret = +0.000751`, `long_n = 4,048`) and `qp_02` (`+0.001432`, `long_n = 2,352`) outperformed `qp_01` (`-0.000508`), `qp_03` (`-0.001159`), and `sp_04` (`+0.000164`), yet `sp_03` was selected `0–1` times across all 3 seeds.
