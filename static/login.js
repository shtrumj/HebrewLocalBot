const form = document.getElementById("loginForm");
const msg = document.getElementById("loginMsg");

function nextTarget() {
  const params = new URLSearchParams(location.search);
  const raw = (params.get("next") || "/admin#calls").trim();
  if (!raw.startsWith("/") || raw.startsWith("//") || raw.startsWith("/login")) {
    return "/admin#calls";
  }
  if (raw === "/admin" || raw === "/admin/") {
    return "/admin#calls";
  }
  return raw;
}

async function alreadyIn() {
  try {
    const res = await fetch("/api/auth/me", { credentials: "same-origin" });
    const data = await res.json();
    if (data?.authenticated) {
      location.replace(nextTarget());
    }
  } catch (_) {
    /* stay on login */
  }
}

form?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const body = Object.fromEntries(new FormData(form).entries());
  const btn = form.querySelector('button[type="submit"]');
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = "מתחבר…";
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: String(body.username || "").trim(),
        password: String(body.password || ""),
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (msg) msg.textContent = data.detail || "ההתחברות נכשלה.";
      return;
    }
    location.replace(nextTarget());
  } catch (_) {
    if (msg) msg.textContent = "לא ניתן להתחבר לשרת.";
  } finally {
    if (btn) btn.disabled = false;
  }
});

alreadyIn();
