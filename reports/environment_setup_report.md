# STRATYN — Phase 0B RL Python Environment Setup & Verification Report

**Report Date:** 2026-12-03  
**Phase 0B Status:** **PASS (RL Python 3.11.9 Virtual Environment Verified)**

---

## 1. Environment & Hardware Profile

- **Virtual Environment Interpreter:** `.venv/Scripts/python.exe` (created via `C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv --system-site-packages`)
- **Python Version:** `3.11.9` (global Python 3.11.9 and Python 3.15 untouched)
- **Operating System:** `Windows-10-10.0.26300-SP0`
- **CPU / GPU:** `12` logical CPU cores | `CUDA: False` (`torch 2.15.0+cpu`)
- **System Memory:** `16,075 MB` total physical RAM (`5,935 MB` available at inspection)
- **Pinned Dependencies File:** [`requirements.txt`](file:///c:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/requirements.txt)

---

## 2. Installed & Verified Core Packages

| Package | Version | Notes |
|---|---|---|
| `torch` | `2.15.0` (`+cpu`) | Existing version preserved untouched |
| `numpy` | `2.4.6` | Existing version preserved untouched |
| `pandas` | `3.1.1` | Existing version preserved untouched |
| `scipy` | `1.17.1` | Existing version preserved untouched |
| `scikit-learn` | `1.9.1` | Existing version preserved untouched |
| `pyarrow` | `26.0.1` | Existing version preserved untouched |
| `gymnasium` | `1.4.0` | Installed in `.venv` |
| `stable-baselines3` | `2.9.2` | Installed in `.venv` |
| `sb3-contrib` | `2.9.2` | Installed in `.venv` (provides `MaskablePPO` / `ActionMasker`) |
| `farama-notifications` | `0.0.6` | Installed in `.venv` |

---

## 3. Smoke Tests & Compatibility Results

Executed inside `.venv\Scripts\python.exe` (synthetic in-memory environment; no market data training):

1. **Torch CPU Tensor Smoke Test:** **PASS** (`2x2` matrix multiply verified).
2. **Gymnasium Reset/Step Smoke Test (`Discrete(9)`):** **PASS** (observation shape `(16,)`, `float32`, float reward).
3. **Stable-Baselines3 `PPO` Smoke Test + Fixed-Seed Determinism:** **PASS** (seed `123`, 64-step in-memory fit, deterministic action `1`, identical checksum weight `1.0111368` across repeated runs).
4. **SB3-Contrib `MaskablePPO` Smoke Test + Fixed-Seed Determinism:** **PASS** (seed `123`, explicit action mask verified, deterministic action `1`, identical checksum weight `1.0191991` across repeated runs).
5. **Existing V2 Test Suite Compatibility (`python -m trained_agents_v2.tests.test_v2_suite`):** **PASS** (`8/8` tests in `1.602s`).

---

## 4. Clearance Gate

- **Phase 0B (RL Environment):** **CLEARED**
- **Phase 0A (Authentic Quant Layer):** **BLOCKED** (`quant_layer/` remains `0/167` files; see `reports/quant_layer_recovery_report.md`).
- **Next Phases (Phase 1–9):** **HOLD / STOP** until authentic `quant_layer/` source is restored.
