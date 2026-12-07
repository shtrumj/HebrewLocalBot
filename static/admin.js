const state = {
  settings: null,
  meta: null,
};

const statsRow = document.getElementById("statsRow");
const modelsForm = document.getElementById("modelsForm");
const pbxForm = document.getElementById("pbxForm");
const modelsMsg = document.getElementById("modelsMsg");
const pbxMsg = document.getElementById("pbxMsg");
const pbxStatus = document.getElementById("pbxStatus");
const callsResults = document.getElementById("callsResults");
const customersResults = document.getElementById("customersResults");
const insightsResults = document.getElementById("insightsResults");
const problemsResults = document.getElementById("problemsResults");

function fieldInput(key, value, meta) {
  const conf = meta?.fields?.[key] || { type: "text", label: key };
  const label = document.createElement("label");
  label.className = "field";
  label.dataset.key = key;
  const title = document.createElement("span");
  title.textContent = conf.label || key;
  label.appendChild(title);

  let input;
  if (conf.type === "select") {
    input = document.createElement("select");
    for (const opt of conf.options || []) {
      const option = document.createElement("option");
      option.value = opt;
      option.textContent = opt;
      if (String(value) === String(opt)) option.selected = true;
      input.appendChild(option);
    }
  } else if (conf.type === "bool") {
    input = document.createElement("select");
    for (const [val, text] of [
      ["1", "כן"],
      ["0", "לא"],
    ]) {
      const option = document.createElement("option");
      option.value = val;
      option.textContent = text;
      if (String(value) === val) option.selected = true;
      input.appendChild(option);
    }
  } else {
    input = document.createElement("input");
    input.type = conf.type === "password" ? "password" : conf.type === "number" ? "number" : "text";
    input.value = value ?? "";
  }
  input.name = key;
  label.appendChild(input);
  return label;
}

function renderSettingsForms() {
  const groups = state.settings.groups;
  const meta = state.meta;
  modelsForm.innerHTML = "";
  pbxForm.innerHTML = "";
  for (const key of Object.keys(groups.models || {})) {
    modelsForm.appendChild(fieldInput(key, groups.models[key], meta));
  }
  for (const key of Object.keys(groups.pbx || {})) {
    pbxForm.appendChild(fieldInput(key, groups.pbx[key], meta));
  }
}

function collectForm(form) {
  const data = {};
  for (const el of form.querySelectorAll("input, select")) {
    if (!el.name) continue;
    data[el.name] = el.value;
  }
  return data;
}

async function loadSettings() {
  const res = await fetch("/api/admin/settings");
  const data = await res.json();
  state.settings = data;
  state.meta = data.meta;
  renderSettingsForms();
}

async function saveGroup(group, form, msgEl) {
  msgEl.textContent = "שומר…";
  const values = collectForm(form);
  const res = await fetch("/api/admin/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values }),
  });
  if (!res.ok) {
    msgEl.textContent = "שמירה נכשלה";
    return;
  }
  const data = await res.json();
  state.settings = data;
  state.meta = data.meta;
  renderSettingsForms();
  msgEl.textContent = "נשמר בהצלחה";
}

async function loadDashboard() {
  const res = await fetch("/api/admin/dashboard");
  const data = await res.json();
  const s = data.stats || {};
  statsRow.innerHTML = `
    <div class="stat"><strong>${s.calls ?? 0}</strong><span>שיחות</span></div>
    <div class="stat"><strong>${s.customers ?? 0}</strong><span>לקוחות</span></div>
    <div class="stat"><strong>${s.problems ?? 0}</strong><span>בעיות</span></div>
    <div class="stat"><strong>${s.negative_calls ?? 0}</strong><span>טון שלילי</span></div>
  `;
  const a = data.asterisk || {};
  pbxStatus.innerHTML = `
    <div><strong>סטטוס PBX:</strong> ${a.connected ? "מחובר" : "מנותק"} · חיים: ${a.live_calls ?? 0}</div>
    <div>Host: ${a.host || "-"} · Live stream: ${a.live_stream ? "פעיל" : "כבוי"}</div>
    <div>Events: ${a.events_seen ?? 0} · Hangups: ${a.hangups_seen ?? 0}</div>
  `;

  insightsResults.innerHTML = (data.insights || [])
    .map(
      (i) => `
      <article class="card">
        <div class="card-meta"><span class="badge">${i.kind}</span><span>${i.created_at || ""}</span></div>
        <h3>${escapeHtml(i.title || "")}</h3>
        <p>${escapeHtml(i.detail || "")}</p>
      </article>`
    )
    .join("") || `<p class="card">אין תובנות עדיין — הן יופיעו אחרי שיחות עם דפוסים חוזרים.</p>`;

  problemsResults.innerHTML = (data.top_problems || [])
    .map(
      (p) => `
      <article class="card">
        <div class="card-meta">
          <span class="badge neg">×${p.occurrence_count}</span>
          <span>${escapeHtml(p.customer_name || "כללי")}</span>
          <span>${escapeHtml(p.last_seen_at || "")}</span>
        </div>
        <h3>${escapeHtml(p.title || "")}</h3>
      </article>`
    )
    .join("");
}

function vibeBadge(label) {
  if (label === "חיובי") return "pos";
  if (label === "שלילי") return "neg";
  return "neu";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderCalls(items) {
  callsResults.innerHTML =
    items
      .map(
        (c) => `
    <article class="card">
      <div class="card-meta">
        <span>${escapeHtml(c.started_at || "")}</span>
        <span>שלוחה ${escapeHtml(c.extension || "-")}</span>
        <span>מ-${escapeHtml(c.source_phone || "-")}</span>
        <span>${escapeHtml(c.customer_name || "לקוח לא מזוהה")}</span>
        <span class="badge ${vibeBadge(c.vibe_label)}">${escapeHtml(c.vibe_label || "ניטרלי")}</span>
      </div>
      <h3>${escapeHtml(c.subject || "ללא נושא")}</h3>
      <p>${escapeHtml((c.transcript || "").slice(0, 280))}${(c.transcript || "").length > 280 ? "…" : ""}</p>
    </article>`
      )
      .join("") || `<p class="card">לא נמצאו שיחות.</p>`;
}

function renderCustomers(items) {
  customersResults.innerHTML =
    items
      .map(
        (c) => `
    <article class="card">
      <div class="card-meta">
        <span class="badge ${Number(c.vibe_avg) < -0.2 ? "neg" : Number(c.vibe_avg) > 0.2 ? "pos" : "neu"}">
          vibe ${Number(c.vibe_avg || 0).toFixed(2)}
        </span>
        <span>${c.call_count || 0} שיחות</span>
        <span>${escapeHtml(c.phones || "")}</span>
      </div>
      <h3>${escapeHtml(c.name || "ללא שם")}</h3>
      <p>${escapeHtml(c.company || "")}${c.notes ? " · " + escapeHtml(c.notes) : ""}</p>
    </article>`
      )
      .join("") || `<p class="card">אין לקוחות עדיין.</p>`;
}

async function searchCalls(form) {
  const params = new URLSearchParams(new FormData(form));
  const res = await fetch(`/api/admin/calls?${params.toString()}`);
  const data = await res.json();
  renderCalls(data.items || []);
}

async function searchCustomers(form) {
  const params = new URLSearchParams(new FormData(form));
  const res = await fetch(`/api/admin/customers?${params.toString()}`);
  const data = await res.json();
  renderCustomers(data.items || []);
}

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      const active = panel.id === `panel-${tab}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
    });
  });
});

document.getElementById("saveModelsBtn").addEventListener("click", () => {
  saveGroup("models", modelsForm, modelsMsg);
});
document.getElementById("savePbxBtn").addEventListener("click", () => {
  saveGroup("pbx", pbxForm, pbxMsg);
});
document.getElementById("callsSearch").addEventListener("submit", (e) => {
  e.preventDefault();
  searchCalls(e.target);
});
document.getElementById("customersSearch").addEventListener("submit", (e) => {
  e.preventDefault();
  searchCustomers(e.target);
});

await loadSettings();
await loadDashboard();
await searchCalls(document.getElementById("callsSearch"));
await searchCustomers(document.getElementById("customersSearch"));
