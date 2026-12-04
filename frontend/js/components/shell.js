import { api } from "../api/client.js";

const NAV_GROUPS = [
  {
    label: "Overview",
    items: [{ href: "/index.html", title: "Dashboard", id: "dashboard" }],
  },
  {
    label: "Markets",
    items: [
      { href: "/universe.html", title: "NSE Universe", id: "universe" },
      { href: "/sector.html", title: "Sector Intelligence", id: "sector" },
    ],
  },
  {
    label: "Intelligence",
    items: [
      { href: "/lab.html", title: "Strategy Lab", id: "lab" },
      { href: "/flow.html", title: "Market Flow", id: "flow" },
      { href: "/stock.html?symbol=RELIANCE", title: "Stock Intelligence", id: "stock" },
      { href: "/smart.html", title: "Smart Money", id: "smart" },
    ],
  },
  {
    label: "Portfolio & Risk",
    items: [
      { href: "/paper.html", title: "Paper Trading", id: "paper" },
      { href: "/risk.html", title: "Risk Monitor", id: "risk" },
    ],
  },
  {
    label: "System",
    items: [
      { href: "/events.html", title: "Alerts & Events", id: "events" },
      { href: "/sources.html", title: "Data Sources", id: "sources" },
    ],
  },
];

export function fmtVal(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

export function pillHtml(label, cls = "") {
  const c = (cls || String(label || "")).toLowerCase().replace(/[^a-z0-9_-]/g, "");
  return `<span class="pill ${c}">${label}</span>`;
}

export async function mountShell({ activeId, title, onAuthenticated }) {
  const root = document.getElementById("app-shell");
  const navHtml = NAV_GROUPS.map(g => {
    const links = g.items
      .map(i => `<a class="nav-link ${i.id === activeId ? "active" : ""}" href="${i.href}">${i.title}</a>`)
      .join("");
    return `<div><div class="nav-group-label">${g.label}</div>${links}</div>`;
  }).join("");

  root.innerHTML = `
    <div class="app-layout">
      <aside class="sidebar" id="stratyn-sidebar">
        <div class="brand">
          <span class="brand-title">STRATYN</span>
          <span class="paper-badge">PAPER ONLY</span>
        </div>
        ${navHtml}
      </aside>
      <div class="main-area">
        <header class="topbar">
          <div class="topbar-left">
            <button class="mobile-toggle" id="btn-nav-toggle">Menu</button>
            <span class="page-title">${title}</span>
          </div>
          <div class="topbar-right">
            <span id="hdr-status" class="pill">CHECKING</span>
            <span id="hdr-auth" class="pill">SESSION</span>
            <button id="btn-logout" style="display:none">Lock</button>
          </div>
        </header>
        <div class="content" id="page-content">
          <div id="auth-gate" class="card" style="display:none;max-width:460px;">
            <div class="card-title">STRATYN Workstation Session Unlock</div>
            <p style="color:var(--text-secondary);margin-top:0">
              Enter your local <code>STRATYN_API_KEY</code> once to establish an <code>HttpOnly; SameSite=Strict</code> browser session via Rust Gateway (<code>127.0.0.1:8080</code>). The key is never stored in browser JavaScript.
            </p>
            <form id="auth-form" class="controls-row">
              <input id="auth-key-input" type="password" placeholder="STRATYN_API_KEY" required style="flex:1" />
              <button type="submit" class="primary">Unlock</button>
            </form>
            <div id="auth-err" class="banner-err" style="display:none;margin-top:8px"></div>
          </div>
          <div id="main-slots"></div>
        </div>
      </div>
    </div>
  `;

  document.getElementById("btn-nav-toggle")?.addEventListener("click", () => {
    document.getElementById("stratyn-sidebar")?.classList.toggle("open");
  });

  const authGate = document.getElementById("auth-gate");
  const mainSlots = document.getElementById("main-slots");
  const hdrStatus = document.getElementById("hdr-status");
  const hdrAuth = document.getElementById("hdr-auth");
  const btnLogout = document.getElementById("btn-logout");

  const refreshAuth = async () => {
    try {
      const sess = await api.getSession();
      if (sess.authenticated) {
        authGate.style.display = "none";
        mainSlots.style.display = "block";
        hdrAuth.textContent = "SESSION OK";
        hdrAuth.className = "pill healthy";
        btnLogout.style.display = "inline-block";
        try {
          const st = await api.getStatus();
          hdrStatus.textContent = st.status;
          hdrStatus.className = `pill ${st.status.toLowerCase()}`;
        } catch {
          hdrStatus.textContent = "DEGRADED";
          hdrStatus.className = "pill degraded";
        }
        onAuthenticated?.(mainSlots);
      } else {
        authGate.style.display = "block";
        mainSlots.style.display = "none";
        hdrAuth.textContent = "LOCKED";
        hdrAuth.className = "pill unavailable";
        hdrStatus.textContent = "LOCKED";
        btnLogout.style.display = "none";
      }
    } catch {
      hdrStatus.textContent = "GATEWAY OFFLINE";
      hdrStatus.className = "pill unavailable";
    }
  };

  document.getElementById("auth-form")?.addEventListener("submit", async e => {
    e.preventDefault();
    const errEl = document.getElementById("auth-err");
    errEl.style.display = "none";
    const key = document.getElementById("auth-key-input").value;
    try {
      await api.loginSession(key);
      document.getElementById("auth-key-input").value = "";
      await refreshAuth();
    } catch (err) {
      errEl.textContent = err.message || "Authentication failed";
      errEl.style.display = "block";
    }
  });

  btnLogout?.addEventListener("click", async () => {
    await api.logoutSession();
    await refreshAuth();
  });

  await refreshAuth();
}
