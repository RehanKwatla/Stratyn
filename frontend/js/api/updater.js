export class UpdateManager {
  constructor() {
    this._timers = new Map();
    this._callbacks = new Map();
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        for (const fn of this._callbacks.values()) {
          try { fn(); } catch {}
        }
      }
    });
  }

  register(name, fn, intervalMs = 15000) {
    this.unregister(name);
    this._callbacks.set(name, fn);
    const tick = () => {
      if (!document.hidden) fn();
    };
    tick();
    const id = setInterval(tick, intervalMs);
    this._timers.set(name, id);
  }

  unregister(name) {
    const id = this._timers.get(name);
    if (id) clearInterval(id);
    this._timers.delete(name);
    this._callbacks.delete(name);
  }

  stopAll() {
    for (const id of this._timers.values()) clearInterval(id);
    this._timers.clear();
    this._callbacks.clear();
  }
}

export const updater = new UpdateManager();
