const API_BASE = "/api/v1";

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export class StratynApiClient {
  constructor({ baseUrl = API_BASE, timeoutMs = 8000 } = {}) {
    this.baseUrl = baseUrl;
    this.timeoutMs = timeoutMs;
    this._inFlight = new Map();
  }

  cancelKey(key) {
    const prev = this._inFlight.get(key);
    if (prev) {
      prev.abort();
      this._inFlight.delete(key);
    }
  }

  async request(path, { method = "GET", body = null, key = null, retries = 1 } = {}) {
    if (key) this.cancelKey(key);
    const maxAttempts = method === "GET" ? retries + 1 : 1;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const controller = new AbortController();
      if (key) this._inFlight.set(key, controller);
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);

      try {
        const opts = {
          method,
          credentials: "same-origin",
          signal: controller.signal,
          headers: {
            "x-request-id": crypto.randomUUID ? crypto.randomUUID() : `req-${Date.now()}`,
          },
        };
        if (body !== null) {
          opts.headers["Content-Type"] = "application/json";
          opts.body = JSON.stringify(body);
        }

        const resp = await fetch(`${this.baseUrl}${path}`, opts);
        clearTimeout(timer);
        if (key) this._inFlight.delete(key);

        if (!resp.ok) {
          let errJson = null;
          try { errJson = await resp.json(); } catch {}
          throw new ApiError(
            resp.status,
            errJson?.code || `HTTP_${resp.status}`,
            errJson?.message || `Request failed with HTTP ${resp.status}`
          );
        }
        return await resp.json();
      } catch (err) {
        clearTimeout(timer);
        if (err.name === "AbortError") {
          throw new ApiError(408, "REQUEST_CANCELLED_OR_TIMEOUT", "Request aborted or timed out");
        }
        if (attempt === maxAttempts - 1 || (err instanceof ApiError && err.status < 500)) {
          throw err;
        }
        await new Promise(r => setTimeout(r, 250 * (attempt + 1)));
      }
    }
  }

  getHealth() { return this.request("/health", { key: "health" }); }
  getSession() { return this.request("/auth/session", { retries: 0 }); }
  loginSession(apiKey) { return this.request("/auth/session", { method: "POST", body: { api_key: apiKey }, retries: 0 }); }
  logoutSession() { return this.request("/auth/logout", { method: "POST", retries: 0 }); }
  getStatus() { return this.request("/status", { key: "status" }); }

  getUniverse({ q = "", feedTier = "ALL", dominanceSide = "ALL", page = 1, pageSize = 50 } = {}) {
    const p = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    if (q) p.set("q", q);
    if (feedTier && feedTier !== "ALL") p.set("feed_tier", feedTier);
    if (dominanceSide && dominanceSide !== "ALL") p.set("dominance_side", dominanceSide);
    return this.request(`/flow/universe?${p.toString()}`, { key: "universe" });
  }

  getFlow(symbol) { return this.request(`/flow/${encodeURIComponent(symbol)}`, { key: `flow:${symbol}` }); }
  getFlowHistory(symbol, { limit = 100, start = null, end = null } = {}) {
    const p = new URLSearchParams({ limit: String(limit) });
    if (start) p.set("start", start);
    if (end) p.set("end", end);
    return this.request(`/flow/${encodeURIComponent(symbol)}/history?${p.toString()}`, { key: `hist:${symbol}` });
  }
  getSources(symbol) { return this.request(`/sources/${encodeURIComponent(symbol)}`, { key: `src:${symbol}` }); }
  getCandidates(symbol, includeMarketLab = true) {
    return this.request(`/candidates/${encodeURIComponent(symbol)}?include_market_lab=${includeMarketLab}`, { key: `cands:${symbol}` });
  }
  getMarket(symbol) { return this.request(`/market/${encodeURIComponent(symbol)}`, { key: `mkt:${symbol}` }); }
  getRisk(symbol) { return this.request(`/risk/${encodeURIComponent(symbol)}`, { key: `risk:${symbol}` }); }
  runSelection(symbol, payload) { return this.request(`/selection/${encodeURIComponent(symbol)}`, { method: "POST", body: payload }); }
  runSimulate(payload) { return this.request("/simulate", { method: "POST", body: payload }); }

  // H6 Live Paper Trading & Portfolio Intelligence
  getPaperStatus() { return this.request("/paper/status", { key: "paper_status" }); }
  getPaperPortfolio() { return this.request("/paper/portfolio", { key: "paper_portfolio" }); }
  getPaperPositions() { return this.request("/paper/positions", { key: "paper_positions" }); }
  getPaperOrders(limit = 50) { return this.request(`/paper/orders?limit=${limit}`, { key: "paper_orders" }); }
  getPaperFills(limit = 50) { return this.request(`/paper/fills?limit=${limit}`, { key: "paper_fills" }); }
  getPaperPerformance() { return this.request("/paper/performance", { key: "paper_perf" }); }
  getPaperFeedStatus() { return this.request("/paper/feed-status", { key: "paper_feed" }); }
  startPaperEngine() { return this.request("/paper/start", { method: "POST", body: {} }); }
  pausePaperEngine() { return this.request("/paper/pause", { method: "POST", body: {} }); }
  executePaperDecision(payload) { return this.request("/paper/execute-decision", { method: "POST", body: payload }); }
  cancelPaperOrder(orderId) { return this.request(`/paper/orders/${encodeURIComponent(orderId)}/cancel`, { method: "POST", body: {} }); }

  openEventStream({ onEvent, onStatus }) {
    const es = new EventSource(`${this.baseUrl}/events/stream`, { withCredentials: true });
    es.onopen = () => onStatus?.("CONNECTED");
    es.onerror = () => onStatus?.("DISCONNECTED");
    const handle = (type, ev) => {
      try {
        onEvent?.(type, ev.lastEventId || null, JSON.parse(ev.data));
      } catch {
        onEvent?.(type, ev.lastEventId || null, { raw: ev.data });
      }
    };
    es.addEventListener("heartbeat", ev => handle("heartbeat", ev));
    es.addEventListener("alert", ev => handle("alert", ev));
    es.addEventListener("state", ev => handle("state", ev));
    es.onmessage = ev => handle("message", ev);
    return es;
  }
}

export const api = new StratynApiClient();
