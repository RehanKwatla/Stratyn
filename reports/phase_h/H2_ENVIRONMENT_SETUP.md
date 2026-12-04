# Phase H2 — Environment Setup

## 1. Host Toolchain & Service Audit

| Component | Status | Details |
| :--- | :--- | :--- |
| `rustup` | `NOT_INSTALLED` | Not found on `PATH` |
| `rustc` | `NOT_INSTALLED` | Not found on `PATH` |
| `cargo` | `NOT_INSTALLED` | Not found on `PATH` |
| `docker` CLI | Installed | `C:\Program Files\Docker\Docker\resources\bin\docker.exe` |
| Docker Desktop Daemon | `NOT_RUNNING` | `npipe:////./pipe/dockerDesktopLinuxEngine` unreachable |
| Python Environment | Present | `D:\06_MetaRL\.venv311` (Python 3.11.15, untouched in H2) |

## 2. Port Availability Audit

| Port | Purpose | Host Status | H2 Resolution |
| :--- | :--- | :--- | :--- |
| `5432` | Default PostgreSQL | **Occupied (Listen)** | Mapped Docker TimescaleDB to `127.0.0.1:5433` (`TIMESCALEDB_HOST_PORT=5433`) |
| `6379` | Redis | Free | Bound to `127.0.0.1:6379` |
| `8100` | Python Intelligence Service (H3) | Free | Configured in `.env.example` as `PYTHON_INTEL_URL=http://127.0.0.1:8100` |
| `8810` | Market Lab (`D:\market-lab-audit\app.py`) | Free | Configured in `.env.example` as `MARKET_LAB_URL=http://127.0.0.1:8810` |
| `8080` | STRATYN Rust Gateway | Free | Configured in `.env.example` as `HOST=127.0.0.1`, `PORT=8080` |

## 3. Environment Configuration (`.env.example` & `.gitignore`)

- Created `D:\06_MetaRL\.env.example` with placeholders (`POSTGRES_PASSWORD=CHANGE_ME`, `STRATYN_API_KEY=CHANGE_ME`) and `PAPER_TRADING_ONLY=true`.
- Updated `D:\06_MetaRL\.gitignore` to ignore `.env`.

## 4. Operator Setup Steps Required to Unblock Live Execution

1. **Install Rust Toolchain (Windows):**
   ```powershell
   winget install Rustlang.Rustup
   ```
   Or download from `https://rustup.rs`, then restart the terminal and verify `rustc --version` and `cargo --version`.
2. **Start Docker Desktop:**
   Launch Docker Desktop and wait until the Linux engine pipe is active.
3. **Create `.env` from template:**
   ```powershell
   Copy-Item .env.example .env
   # Edit .env to set strong local values for POSTGRES_PASSWORD and STRATYN_API_KEY
   ```
4. **Start Infrastructure & Verify Rust Gateway:**
   ```powershell
   docker compose --env-file .env -f infra/docker-compose.yml up -d
   cd backend
   cargo test
   cargo run
   ```
