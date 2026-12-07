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
const customersMsg = document.getElementById("customersMsg");
const lexiconResults = document.getElementById("lexiconResults");
const lexiconMsg = document.getElementById("lexiconMsg");
const insightsResults = document.getElementById("insightsResults");
const problemsResults = document.getElementById("problemsResults");

const callDetailDialog = document.getElementById("callDetailDialog");
const callDetailTitle = document.getElementById("callDetailTitle");
const callDetailMeta = document.getElementById("callDetailMeta");
const callDetailAudio = document.getElementById("callDetailAudio");
const callDetailSpeakers = document.getElementById("callDetailSpeakers");
const callDetailRaw = document.getElementById("callDetailRaw");
const callDetailRetranscribeStatus = document.getElementById("callDetailRetranscribeStatus");
const retranscribeBtn = document.getElementById("retranscribeBtn");
let activeCallDetailId = "";

const KIND_LABELS = {
  brand: "מותג",
  name: "שם",
  phrase: "ביטוי",
  term: "מונח",
};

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

function speakerLabel(speaker) {
  if (speaker === "caller") return "לקוח";
  if (speaker === "agent") return "נציג";
  return "משולב";
}

function renderCallDetail(call, callId) {
  const id = call.call_id || call.id || callId;
  activeCallDetailId = id;
  const who =
    call.caller || call.source_phone || call.customer_name || call.channel || id;
  callDetailTitle.textContent = who;
  callDetailMeta.textContent = [
    call.started_at || "",
    call.extension || call.connected_line
      ? `שלוחה ${call.extension || call.connected_line}`
      : "",
    call.subject || "",
    call.status || "",
    (call.speakers || []).map(speakerLabel).join(" · "),
  ]
    .filter(Boolean)
    .join(" · ");

  const audio = call.audio || {};
  const kinds = [
    ["mixed", "הקלטה מלאה (מקומית)"],
    ["caller", "ערוץ לקוח"],
    ["agent", "ערוץ נציג"],
  ];
  const hasAudio = Boolean(audio.mixed || audio.caller || audio.agent);
  if (retranscribeBtn) {
    retranscribeBtn.disabled = !hasAudio;
    retranscribeBtn.title = hasAudio
      ? "תמלול מחדש לפי ערוץ לקוח/נציג"
      : "אין הקלטה מקומית לתמלול מחדש";
  }
  callDetailAudio.innerHTML =
    kinds
      .filter(([k]) => audio[k])
      .map(
        ([k, label]) => `
        <label class="field">
          ${label}
          <audio controls preload="metadata" src="/api/calls/${encodeURIComponent(id)}/audio/${k}"></audio>
        </label>`
      )
      .join("") ||
    `<p class="live-empty">אין הקלטה מקומית לשיחה זו.</p>`;

  const segments = Array.isArray(call.segments) ? call.segments : [];
  if (segments.length) {
    const turns = [];
    for (const seg of segments) {
      const speaker = seg.speaker || "mixed";
      const text = (seg.text || "").trim();
      if (!text) continue;
      const last = turns[turns.length - 1];
      const isFinal = !!seg.final;
      if (last && last.speaker === speaker) {
        if (!isFinal && !last.final) {
          last.text = text;
          last.t1 = seg.t1 ?? last.t1;
        } else if (isFinal && last.final) {
          last.text = `${last.text} ${text}`.trim();
          last.t1 = seg.t1 ?? last.t1;
        } else if (isFinal && !last.final) {
          last.text = text;
          last.final = true;
          last.t1 = seg.t1 ?? last.t1;
        } else {
          turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal });
        }
      } else {
        turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal });
      }
    }
    callDetailSpeakers.innerHTML = turns
      .map(
        (t) => `
        <article class="speaker-turn ${t.speaker}">
          <div class="who">${speakerLabel(t.speaker)}${t.t0 != null ? ` · ${Number(t.t0).toFixed(1)}s` : ""}</div>
          <p dir="auto">${escapeHtml(t.text)}</p>
        </article>`
      )
      .join("");
  } else {
    const text =
      call.text || call.final_text || call.partial_text || call.transcript || "";
    callDetailSpeakers.innerHTML = text
      ? `<article class="speaker-turn mixed"><div class="who">משולב</div><p dir="auto">${escapeHtml(text)}</p></article>`
      : `<p class="live-empty">אין תמליל עדיין.</p>`;
  }
  callDetailRaw.textContent =
    call.text || call.final_text || call.partial_text || call.transcript || "";
}

async function openCallDetail(callId) {
  if (!callDetailDialog || !callId) return;
  activeCallDetailId = callId;
  callDetailTitle.textContent = "טוען שיחה…";
  callDetailMeta.textContent = "";
  if (callDetailRetranscribeStatus) callDetailRetranscribeStatus.textContent = "";
  callDetailAudio.innerHTML = "";
  callDetailSpeakers.innerHTML = `<p class="live-empty">טוען תמליל מלא…</p>`;
  callDetailRaw.textContent = "";
  callDetailDialog.showModal();
  try {
    let res = await fetch(`/api/calls/live/${encodeURIComponent(callId)}`);
    if (!res.ok) {
      res = await fetch(`/api/admin/calls/${encodeURIComponent(callId)}`);
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const call = await res.json();
    renderCallDetail(call, callId);
  } catch (err) {
    callDetailSpeakers.innerHTML = `<p class="live-empty">לא ניתן לפתוח את השיחה.</p>`;
  }
}

async function retranscribeActiveCall() {
  if (!activeCallDetailId || !retranscribeBtn) return;
  retranscribeBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "מתמלל מחדש מההקלטה המקומית…";
  }
  try {
    const res = await fetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/retranscribe`,
      { method: "POST" }
    );
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || `HTTP ${res.status}`);
    }
    const result = await res.json();
    renderCallDetail(
      {
        call_id: result.call_id || activeCallDetailId,
        text: result.text,
        final_text: result.text,
        transcript: result.text,
        segments: result.segments || [],
        audio: result.audio || {},
        speakers: ["mixed"],
        status: "ended",
        ...(result.manifest || {}),
      },
      activeCallDetailId
    );
    if (callDetailRetranscribeStatus) {
      const ms = result.processing_ms != null ? ` · ${Math.round(result.processing_ms)}ms` : "";
      callDetailRetranscribeStatus.textContent = `תמלול מחדש הושלם${ms}`;
    }
  } catch (err) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "תמלול מחדש נכשל — נסה שוב.";
    }
    retranscribeBtn.disabled = false;
  }
}

function renderCalls(items) {
  callsResults.innerHTML =
    items
      .map((c) => {
        const id = c.call_id || c.id || "";
        return `
    <article class="card call-card" data-call-id="${escapeHtml(id)}" tabindex="0" role="button">
      <div class="card-meta">
        <span>${escapeHtml(c.started_at || "")}</span>
        <span>שלוחה ${escapeHtml(c.extension || "-")}</span>
        <span>מ-${escapeHtml(c.source_phone || "-")}</span>
        <span>${escapeHtml(c.customer_name || "לקוח לא מזוהה")}</span>
        <span class="badge ${vibeBadge(c.vibe_label)}">${escapeHtml(c.vibe_label || "ניטרלי")}</span>
      </div>
      <h3>${escapeHtml(c.subject || "ללא נושא")}</h3>
      <p>${escapeHtml((c.transcript || "").slice(0, 280))}${(c.transcript || "").length > 280 ? "…" : ""}</p>
      <p class="open-hint">לחץ לפתיחת הקלטה + תמליל מלא</p>
    </article>`;
      })
      .join("") || `<p class="card">לא נמצאו שיחות.</p>`;
}

function renderCustomers(items) {
  customersResults.innerHTML =
    items
      .map(
        (c) => `
    <article class="card" data-customer-id="${escapeHtml(c.id)}">
      <div class="card-meta">
        <span class="badge ${Number(c.vibe_avg) < -0.2 ? "neg" : Number(c.vibe_avg) > 0.2 ? "pos" : "neu"}">
          vibe ${Number(c.vibe_avg || 0).toFixed(2)}
        </span>
        <span>${c.call_count || 0} שיחות</span>
        <span>${escapeHtml(c.phones || "")}</span>
      </div>
      <h3>${escapeHtml(c.name || "ללא שם")}</h3>
      <p>${escapeHtml(c.company || "")}${c.notes ? " · " + escapeHtml(c.notes) : ""}</p>
      <p class="persist-note">נשמר ב-SQLite · משפיע על הטיה לתמלול בשיחות הבאות</p>
      <div class="customer-edit-grid">
        <input data-field="name" value="${escapeHtml(c.name || "")}" placeholder="שם" />
        <input data-field="company" value="${escapeHtml(c.company || "")}" placeholder="חברה / מותג" />
        <input data-field="phone" value="" placeholder="הוסף טלפון" />
        <input data-field="notes" value="${escapeHtml(c.notes || "")}" placeholder="הערות" />
      </div>
      <div class="card-actions">
        <button type="button" data-action="save-customer">שמור לקוח</button>
      </div>
    </article>`
      )
      .join("") || `<p class="card">אין לקוחות עדיין.</p>`;
}

function renderLexicon(items) {
  lexiconResults.innerHTML =
    items
      .map(
        (t) => `
    <article class="card" data-term-id="${escapeHtml(t.id)}">
      <div class="lexicon-row">
        <div class="customer-edit-grid" style="flex:1;min-width:220px">
          <input data-field="term" value="${escapeHtml(t.term || "")}" placeholder="ביטוי / מילה" />
          <select data-field="kind">
            ${["brand", "name", "phrase", "term"]
              .map(
                (k) =>
                  `<option value="${k}" ${t.kind === k ? "selected" : ""}>${KIND_LABELS[k]}</option>`
              )
              .join("")}
          </select>
          <input data-field="notes" value="${escapeHtml(t.notes || "")}" placeholder="הערה" />
        </div>
        <div class="card-actions">
          <button type="button" data-action="save-term" data-id="${escapeHtml(t.id)}">שמור</button>
          <button type="button" data-action="delete-term" data-id="${escapeHtml(t.id)}">מחק</button>
        </div>
      </div>
    </article>`
      )
      .join("") || `<p class="card">עדיין אין מונחים מותאמים. הוסף למשל «טרוט שלום».</p>`;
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

async function loadLexicon() {
  const res = await fetch("/api/admin/lexicon");
  const data = await res.json();
  renderLexicon(data.items || []);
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

callsResults?.addEventListener("click", (e) => {
  const card = e.target.closest("[data-call-id]");
  if (!card) return;
  openCallDetail(card.dataset.callId);
});
callsResults?.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const card = e.target.closest("[data-call-id]");
  if (!card) return;
  e.preventDefault();
  openCallDetail(card.dataset.callId);
});
retranscribeBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  retranscribeActiveCall();
});

document.getElementById("customerCreate")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());
  const res = await fetch("/api/admin/customers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    if (customersMsg) customersMsg.textContent = "לא ניתן להוסיף לקוח.";
    return;
  }
  e.target.reset();
  if (customersMsg) customersMsg.textContent = "לקוח נשמר ל-DB המקומי.";
  await searchCustomers(document.getElementById("customersSearch"));
});

customersResults?.addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-action='save-customer']");
  if (!btn) return;
  const card = btn.closest("[data-customer-id]");
  if (!card) return;
  const id = card.dataset.customerId;
  const payload = {};
  card.querySelectorAll("[data-field]").forEach((input) => {
    payload[input.dataset.field] = input.value;
  });
  if (!payload.phone) delete payload.phone;
  const res = await fetch(`/api/admin/customers/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (customersMsg) {
    customersMsg.textContent = res.ok
      ? "לקוח עודכן — ישפיע על תמלולים הבאים."
      : "עדכון לקוח נכשל.";
  }
  if (res.ok) await searchCustomers(document.getElementById("customersSearch"));
});

document.getElementById("lexiconForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());
  const res = await fetch("/api/admin/lexicon", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    if (lexiconMsg) lexiconMsg.textContent = "לא ניתן להוסיף מונח.";
    return;
  }
  e.target.reset();
  if (lexiconMsg) lexiconMsg.textContent = "נוסף למילון ASR (DB מקומי).";
  await loadLexicon();
});

lexiconResults?.addEventListener("click", async (e) => {
  const saveBtn = e.target.closest("[data-action='save-term']");
  if (saveBtn) {
    const card = saveBtn.closest("[data-term-id]");
    const id = saveBtn.dataset.id;
    if (!card || !id) return;
    const payload = {};
    card.querySelectorAll("[data-field]").forEach((el) => {
      payload[el.dataset.field] = el.value;
    });
    const res = await fetch(`/api/admin/lexicon/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (lexiconMsg) {
      lexiconMsg.textContent = res.ok ? "הביטוי עודכן." : "עדכון נכשל.";
    }
    if (res.ok) await loadLexicon();
    return;
  }
  const btn = e.target.closest("[data-action='delete-term']");
  if (!btn) return;
  const id = btn.dataset.id;
  const res = await fetch(`/api/admin/lexicon/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (lexiconMsg) {
    lexiconMsg.textContent = res.ok ? "המונח הוסר." : "מחיקה נכשלה.";
  }
  if (res.ok) await loadLexicon();
});

await loadSettings();
await loadDashboard();
await searchCalls(document.getElementById("callsSearch"));
await searchCustomers(document.getElementById("customersSearch"));
await loadLexicon();

// Seed a couple brand defaults if lexicon empty.
try {
  const seedRes = await fetch("/api/admin/lexicon");
  const seedData = await seedRes.json();
  if ((seedData.count || 0) === 0) {
    for (const term of ["טרוט שלום", "טרוט", "כל המועצה"]) {
      await fetch("/api/admin/lexicon", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ term, kind: term.includes(" ") ? "phrase" : "brand" }),
      });
    }
    await loadLexicon();
  }
} catch (_) {
  /* ignore seed errors */
}
