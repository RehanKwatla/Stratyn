# C1.3 Historical Mask Comparison (`test` split, `7,230` steps = `57,840` specialist slots)

Evaluated `Data/meta_rl/hybrid_experience_eval30.parquet` (`split="test"`, 30 symbols × 241 days) across all 3 seeds (`42`, `123`, `777`). Because mask availability depends on portfolio state along each trajectory, Mode A (original mask) and Mode B (diagnostic mask) counts are reported per seed:

| Metric | Seed 42 (Mode A / Mode B) | Seed 123 (Mode A / Mode B) | Seed 777 (Mode A / Mode B) |
| --- | --- | --- | --- |
| Total specialist slots | `57,840` / `57,840` | `57,840` / `57,840` | `57,840` / `57,840` |
| Originally valid slots | `57,840` / `57,840` | `57,840` / `57,840` | `57,840` / `57,840` |
| Masked by proposed (`sell_flat`) | `12,670` / `12,117` | `13,967` / `12,910` | `13,879` / `13,025` |
| Remaining feasible (`prop_valid`) | `45,170` / `45,723` | `43,873` / `44,930` | `43,961` / `44,815` |
| `NO_TRADE` availability | `7,230` / `7,230` | `7,230` / `7,230` | `7,230` / `7,230` |
| Valid `SELL` exits preserved (`sell_hold`) | `3,565` / `4,118` | `2,268` / `3,325` | `2,356` / `3,210` |
| `BUY` proposals while holding | `9,257` / `10,118` | `4,750` / `7,169` | `6,917` / `7,930` |
| `HOLD` proposals while flat | `11,329` / `10,903` | `13,253` / `12,129` | `13,500` / `12,679` |

- **Top Mask-Change Symbols (Mode A):** `SAKUMA` (`694–820`), `RICOAUTO` (`670–738`), `INTENTECH` (`579–754`), `TCS` (`553–624`), `RUPA` (`603–625`), `AUROPHARMA` (`515`).
- **Top Mask-Change Months:** `2025-01` (`1,925–1,963`), `2025-02` (`1,463–1,544`), `2025-08` (`1,326–1,366`), `2024-11` (`1,275–1,278`), `2025-03` (`1,192–1,342`).
