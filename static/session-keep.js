/** Keep hlb_session cookie sliding while a tab stays open (until logout). */

const REFRESH_MS = 4 * 60 * 1000;
const RETRY_MS = 20_000;

let timer = null;
let stopped = false;
let onExpired = null;

export function goLogin(nextPath) {
  const next = encodeURIComponent(nextPath || location.pathname + location.search + location.hash);
  location.replace(`/login?next=${next}`);
}

export async function refreshSession() {
  const res = await fetch("/api/auth/refresh", {
    method: "POST",
    credentials: "same-origin",
  });
  if (res.status === 401) {
    return { ok: false, expired: true };
  }
  if (!res.ok) {
    return { ok: false, expired: false };
  }
  const data = await res.json().catch(() => ({}));
  if (!data?.authenticated || !data.user) {
    return { ok: false, expired: true };
  }
  return { ok: true, expired: false, user: data.user };
}

function schedule(ms) {
  if (stopped || timer) return;
  timer = setTimeout(async () => {
    timer = null;
    if (stopped || document.visibilityState === "hidden") {
      schedule(REFRESH_MS);
      return;
    }
    try {
      const result = await refreshSession();
      if (result.expired) {
        stopped = true;
        onExpired?.();
        return;
      }
      schedule(result.ok ? REFRESH_MS : RETRY_MS);
    } catch (_) {
      schedule(RETRY_MS);
    }
  }, ms);
}

/**
 * Renew the session cookie periodically. Calls onSessionExpired once if the
 * server says the session is gone (redirect to login from the caller).
 */
export function startSessionKeepAlive({ onSessionExpired } = {}) {
  stopped = false;
  onExpired = onSessionExpired || (() => goLogin());
  if (timer) return;
  // Immediate touch so a freshly opened tab rewrites cookie max-age.
  refreshSession()
    .then((result) => {
      if (stopped) return;
      if (result.expired) {
        stopped = true;
        onExpired?.();
        return;
      }
      schedule(REFRESH_MS);
    })
    .catch(() => schedule(RETRY_MS));

  document.addEventListener("visibilitychange", () => {
    if (stopped || document.visibilityState !== "visible") return;
    refreshSession().then((result) => {
      if (result.expired) {
        stopped = true;
        onExpired?.();
      }
    });
  });
}

export function stopSessionKeepAlive() {
  stopped = true;
  if (timer) {
    clearTimeout(timer);
    timer = null;
  }
}
