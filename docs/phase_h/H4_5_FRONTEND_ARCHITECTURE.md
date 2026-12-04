# Phase H4.5 — Frontend Architecture

## 1. Workstation Design System (`frontend/css/stratyn.css`)

- Dark-first quantitative terminal palette (`#0B0D10` main, `#12161C` surface, `#191F27` elevated, `#2A313B` borders, `#E8ECF1` primary text, `#8D98A7` secondary text, `#36C98F` Bull, `#F06464` Bear, `#D4AA58` Neutral, `#C6A66B` Accent).
- Responsive CSS grid (`236px` sticky sidebar + fluid main area, collapsing cleanly below `980px` with mobile toggle).

## 2. Pages Retained vs. Created/Extended

| Page | Status | Purpose |
| :--- | :--- | :--- |
| `lab.html`, `sector.html`, `smart.html` | **Retained Intact** | Existing Market Lab 23 swing strategies, sector heatmap, and Smart Money views. |
| `index.html` | **Extended** | STRATYN Market Overview Dashboard (system status, universe & dominance summary, index feed honesty, quick jump). |
| `universe.html` | **Created** | Paginated 2,766-equity NSE Market Watch (search, feed-tier & flow filters, sorting, local watchlist). |
| `flow.html` | **Created** | Market Flow Dashboard (buy/sell%, CVD, imbalance, rupee flow, strength, aggressor `min_samples=20`, OBs, Lightweight Charts historical replay). |
| `stock.html` | **Created** | Unified Stock Intelligence (`?symbol=...` combining market context, Tredye flow, SP-05 non-directional risk, capabilities, and combined candidates). |
| `risk.html` | **Created** | Risk Monitor (SP-05 assessment + `POST /api/v1/selection/{symbol}` `NO_TRADE` gate). |
| `paper.html` | **Created** | Paper Trading Workspace (`PAPER TRADING ONLY` banner, selection + `RiskExecutionBridge` simulation, session log). |
| `events.html` | **Created** | Alerts & Live Events (authenticated SSE `/api/v1/events/stream`, bounded 100-event buffer, pause/resume, deduplication). |
| `sources.html` | **Created** | Data Source Monitor (`/api/v1/status` + `/api/v1/sources/{symbol}` separating `feed_tier` from capabilities). |

## 3. Shared Modules

- `frontend/js/api/client.js` (`StratynApiClient` with `credentials: "same-origin"`, AbortController cancellation, timeout, safe-GET retries, structured errors).
- `frontend/js/api/updater.js` (`UpdateManager` pausing polling when `document.hidden`).
- `frontend/js/components/shell.js` (Unified sidebar, topbar `PAPER ONLY` badge, session unlock gate).
