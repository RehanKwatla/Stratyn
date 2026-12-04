# Phase H4.1 — Tredye Noti Dependency Audit

## 1. Repository & Runtime State (`D:\tredye-noti-audit`)

- **Branch:** `main`
- **Commit SHA:** `08f9b9315c7771b80830512f6e78cfc0fc991029` (`feat(orderblocks): backtest-driven block selection and retest backtest`)
- **Node.js / npm:** `v24.16.0` / `11.13.0` (`package.json` requires `"node": ">=22.5"`)
- **Git Status:** Clean working tree (no source modifications)

## 2. Lockfile Installation (`npm ci --no-audit`)

- **Command:** `npm ci --no-audit`
- **Result:** **PASS** (exit `0`, `added 110 packages in 38s`)
- `package.json` and `package-lock.json` were not modified.

## 3. Read-Only Vulnerability Audit (`npm audit --json`)

- **Vulnerabilities Reported:** `1` total (`0` info, `0` low, `0` moderate, **`1` high**, `0` critical)
- **Affected Package:** `ws` (high severity)
- `npm audit fix` was **not** run, preserving exact lockfile reproducibility.
