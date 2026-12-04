# Phase H4.1.1 — `ws` Security Vulnerability Assessment

## 1. Installed Version & Dependency Path

- **Package:** `ws`
- **Installed Version:** `8.22.2`
- **Dependency Path:** Direct dependency in `D:\tredye-noti-audit\package.json` (`"ws": "^8.22.2"` -> `tredye-flow-alerts@1.0.0 -> ws@8.22.2`).

## 2. Advisory Details (`npm audit --json`)

- **Advisory:** `GHSA-37g9-w4hg-h9qr` — *ws: Memory exhaustion DoS via unbounded automatic pong responses*
- **Severity:** High (CVSS `7.5`, CWE-400 / CWE-770)
- **Affected Range:** `>=8.0.0 <8.23.0`
- **Patched Version:** `>=8.23.0` (`fixAvailable: true`)

## 3. Reachability & Risk Assessment in `tredye-noti`

- `src/upstox/client.js` is the only consumer of `ws` in `D:\tredye-noti-audit`, using `new WebSocket(...)` strictly as an **outbound WebSocket client** connecting to Upstox's authenticated feed (`wss://api.upstox.com/...`).
- `tredye-noti` does **not** run a `WebSocketServer` accepting inbound connections from untrusted clients (real-time dashboard push uses Express SSE `/api/events`).
- **Practical Risk:** **LOW** for local sidecar operation (only Upstox's own feed server could send ping frames over the outbound client connection).
- **Remediation Status:** `package.json` and `package-lock.json` were **not** modified (`npm audit fix` was not run). Upgrading `"ws": "^8.23.0"` is recommended as a minor lockfile-approved maintenance step when ready.
