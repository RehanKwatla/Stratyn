# STRATYN — Authentic Quant Layer Recovery Request

**Status:** **BLOCKED — Authentic `quant_layer/` source not recoverable under current local archives or current GitHub credentials**  
**Timestamp (UTC):** `2026-12-03T06:07:00Z`

---

## 1. Recovery Investigation Summary (Zero-Bypass Audit)

1. **GitHub & Submodule State:**
   - Workspace was unpacked from GitHub archive `C:\Users\ssama\Downloads\Meta-RL-Model-Stratyn-main.zip` (`.git/` absent; GitHub ZIP exports leave submodule folders empty).
   - `.gitmodules` configures submodule `quant_layer` -> `https://github.com/RehanKwatla/Quant-Layer-Stratyn.git`, pinned in `RehanKwatla/Meta-RL-Model-Stratyn` at commit **`7a8dc671fe5b9c53157371fd2fd861ab346c0678`**.
   - Local Git Credential Manager holds GitHub account **`shubh13-sys`** (`X-OAuth-Scopes: gist, repo, workflow`); `gh` CLI is not installed; `~/.ssh` does not exist.
   - Verified `2026-12-03T11:53+05:30`:
     - `GET /user` -> `shubh13-sys` (valid token with full `repo` scope)
     - `GET /user/repository_invitations` -> `0` pending invitations
     - `GET /user/repos?affiliation=owner,collaborator,organization_member` -> shows collaborator `pull/push` access on `RehanKwatla/Meta-RL-Model-Stratyn` and `RehanKwatla/Conservation-Model-Stratym-Attempt-2`, **not** `Quant-Layer-Stratyn`
     - `GET /repos/RehanKwatla/Quant-Layer-Stratyn` -> **`HTTP 404 Not Found`** (and `git ls-remote` returns `remote: Repository not found.`).
   - Exact root cause: Either `RehanKwatla/Quant-Layer-Stratyn` has **not** granted collaborator access to `shubh13-sys` (no invitation sent/accepted), the repo is accessed under a different GitHub account (while Windows Git Credential Manager remains cached as `shubh13-sys`), or the repo was renamed/moved/deleted.
2. **Bounded Local & Archive Search:**
   - Checked `Desktop`, `Documents`, `Downloads`, `OneDrive`, `OneDrive\Desktop`, `OneDrive\Documents`, `C:\Users\ssama`, `D:\06_MetaRL` (`False`), and **`45` `.zip` archives** across user directories (`0` hits for `quant_engine`, `CoordinatedQuantEngine`, `StrategyOrchestrator`, `frozen_configs.json`, or `accepted_policies.json`).

---

## 2. Required User Action to Unblock Full Hybrid Execution

Provide the authentic `167`-file `Quant-Layer-Stratyn` tree via **either Option A or Option B**:

### Option A — GitHub Collaborator Access + Submodule Clone
- **Exact Repository URL:** `https://github.com/RehanKwatla/Quant-Layer-Stratyn.git`
- **Pinned Commit SHA:** `7a8dc671fe5b9c53157371fd2fd861ab346c0678`
- **Required Collaborator Permissions:** Grant **Read (Pull)** access on `RehanKwatla/Quant-Layer-Stratyn` to GitHub account **`shubh13-sys`** (or run `git clone` with an authorized GitHub session / SSH key that owns or collaborates on that private repo, or supply its updated URL if renamed/moved).
- **Clone Command (into exact destination):**
  ```powershell
  cd c:\Users\ssama\OneDrive\Desktop\Meta-RL-Model-Stratyn-main
  Remove-Item .\quant_layer -Force -Recurse -ErrorAction SilentlyContinue
  git clone https://github.com/RehanKwatla/Quant-Layer-Stratyn.git quant_layer
  git -C quant_layer checkout 7a8dc671fe5b9c53157371fd2fd861ab346c0678
  ```

### Option B — Local Folder or Archive Copy
- **Exact Source Directory to Copy:** Original `quant_layer/` folder (or extracted archive of `Quant-Layer-Stratyn`) containing all `167` expected files (`76` `.py`, `86` `.json`, docs/configs listed in [quant_layer_inventory.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/reports/quant_layer_inventory.json)).
- **Exact Destination:** `c:\Users\ssama\OneDrive\Desktop\Meta-RL-Model-Stratyn-main\quant_layer\`
- **Required Directory / Archive Structure (preserving relative paths under `quant_layer/`):**
  ```text
  quant_layer/
  ├── models/
  │   └── quant_engine/
  │       ├── strategy_orchestrator.py
  │       ├── common/
  │       │   ├── base_strategy.py
  │       │   └── signal_schema.py
  │       ├── backtesting/
  │       │   ├── execution_simulator.py
  │       │   └── portfolio.py
  │       ├── portfolio_risk_quant/
  │       │   └── risk_controller.py
  │       └── ... (4 frozen strategy implementations)
  └── artifacts/
      └── quant/
          ├── phase_2_2/
          │   └── calibration/
          │       └── frozen_configs.json
          ├── phase_2_6/
          │   └── accepted_policies.json
          └── ...
  ```

---

## 3. Post-Recovery Verification & One-Command Hybrid Retraining

Once `quant_layer/` is populated, execute (without modifying any recovered files to force hashes):

1. **Verify File Count & Authenticity Hashes:**
   - Expected `frozen_configs.json` file SHA-256: `a796922e66d51f24ee0bd07b5029bcfc2f20215195688cf92fba6832bec17bdb`
   - Expected canonicalized strategy & Phase 2.6 policy hashes:
     - `QP-01` Momentum: `7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9`
     - `QP-02` Mean Reversion: `C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8`
     - `QP-03` Trend Following: `17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1`
     - `QP-04` Breakout: `8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99`
     - Phase 2.6 Accepted Policy: `8B88D653A3F294398F88B21AE9F04DC76F9D5B15D847C8E60C38577FFF0C426D`
2. **Run Readiness Gate + Full Hybrid Pipeline:**
   ```powershell
   .\.venv\Scripts\python.exe -m meta_rl.training.run_hybrid_retrain_pipeline --check-only
   .\.venv\Scripts\python.exe -m meta_rl.training.run_hybrid_retrain_pipeline
   ```
   Running `run_hybrid_retrain_pipeline` automatically regenerates the causal Hybrid experience dataset (`QP-01..QP-04` + cached OOF/Frozen ML V2), runs `dataset_validator`, evaluates Quant + ML + Hybrid baselines, runs Validation HP search + 3-seed `Discrete(9)` Hybrid `MaskablePPO` training, runs ablations, and freezes [ppo_selector_hybrid_final.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/).
