const POLL_MS = 5000;

const lamp = document.createElement("div");
lamp.className = "studio-lamp";
lamp.id = "studioLamp";
lamp.setAttribute("role", "status");
lamp.setAttribute("aria-live", "polite");
const lens = document.createElement("span");
lens.className = "studio-lamp-lens";
lens.setAttribute("aria-hidden", "true");
lamp.appendChild(lens);

function mountLamp() {
  if (!document.getElementById("studioLamp")) {
    document.body.appendChild(lamp);
  }
}

function paintLamp(state, label) {
  lamp.classList.toggle("is-ready", state === "ready");
  lamp.dataset.state = state;
  lamp.title = label;
  lamp.setAttribute("aria-label", label);
}

async function readJson(url) {
  const res = await fetch(url, { credentials: "same-origin", cache: "no-store" });
  const data = await res.json().catch(() => null);
  return { res, data };
}

async function readStatus() {
  const status = await readJson("/api/system-status");
  if (status.res.ok && status.data && typeof status.data.ready === "boolean") {
    return status.data;
  }

  // Older server without the shared status route: use the existing endpoints.
  const health = await readJson("/api/health");
  if (health.res.status === 401 || (status.res.status === 401 && !status.res.ok)) {
    return { up: true, unknown: true };
  }
  if (!health.res.ok || !health.data) {
    throw new Error("server unavailable");
  }
  const intake = await readJson("/api/admin/call-intake");
  const accepting = intake.res.ok ? intake.data?.accept_new_calls !== false : true;
  const asterisk = health.data.asterisk || {};
  const processing = !asterisk.enabled || Boolean(asterisk.connected);
  return {
    up: true,
    accept_new_calls: accepting,
    processing,
    ready: accepting && processing,
    unknown: !intake.res.ok,
  };
}

async function refreshLamp() {
  try {
    const data = await readStatus();
    if (data.unknown) {
      paintLamp("unknown", "המערכת למעלה. מצב קבלת השיחות אינו זמין במסך זה.");
      return;
    }
    if (data.ready) {
      paintLamp("ready", "המערכת למעלה, מקבלת ומעבדת שיחות");
      return;
    }
    if (data.accept_new_calls === false) {
      paintLamp("paused", "המערכת למעלה, אבל שיחות חדשות לא מתקבלות");
      return;
    }
    paintLamp("not-processing", "המערכת למעלה, אבל החיבור למרכזייה אינו פעיל");
  } catch (_) {
    paintLamp("down", "המערכת לא למעלה");
  }
}

mountLamp();
paintLamp("down", "בודק את מצב המערכת");
refreshLamp();
setInterval(refreshLamp, POLL_MS);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshLamp();
});
window.addEventListener("linenote:intake-changed", refreshLamp);
