import { highlightLoose, mergeLoose } from "./loose-marks.js?v=4";
import { speakerNamesFromCall } from "./speaker-names.js?v=1";
import { bindMixedAudioKaraoke } from "./karaoke-sync.js?v=1";
import { bindCallPlayers, callPlayerMarkup, savedPlaybackRate, waitForPlaybackReady, waitForSeek } from "./call-player.js?v=6";
import {
  goLogin as goLoginShared,
  refreshSession,
  startSessionKeepAlive,
  stopSessionKeepAlive,
} from "./session-keep.js?v=1";

const state = {
  settings: null,
  meta: null,
  user: null,
  displayTimezone: "Asia/Jerusalem",
};

function currentTimezone() {
  return (
    state.settings?.flat?.display_timezone ||
    state.settings?.groups?.models?.display_timezone ||
    state.displayTimezone ||
    "Asia/Jerusalem"
  );
}

function formatDateTime(value) {
  if (value == null || value === "") return "";
  const raw = String(value).trim();
  const dt = new Date(raw);
  if (Number.isNaN(dt.getTime())) return raw;
  try {
    return new Intl.DateTimeFormat("he-IL", {
      timeZone: currentTimezone(),
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(dt);
  } catch (_) {
    return dt.toLocaleString("he-IL", { hour12: false });
  }
}

function isAdmin() {
  return (state.user?.role || "") === "admin";
}

function goLogin() {
  goLoginShared(location.pathname + location.search + location.hash);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, { credentials: "same-origin", ...options });
  if (res.status === 401) {
    goLogin();
    throw new Error("login required");
  }
  return res;
}

const callIntakeBtn = document.getElementById("callIntakeBtn");
const callIntakeStatus = document.getElementById("callIntakeStatus");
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
const correctionsResults = document.getElementById("correctionsResults");
const correctionsMsg = document.getElementById("correctionsMsg");

function apiDetailText(raw, fallback = "") {
  const text = String(raw || "").trim();
  if (!text) return fallback;
  try {
    const data = JSON.parse(text);
    if (typeof data?.detail === "string" && data.detail.trim()) return data.detail.trim();
    if (Array.isArray(data?.detail)) {
      const joined = data.detail
        .map((item) => (typeof item === "string" ? item : item?.msg || ""))
        .filter(Boolean)
        .join(" ");
      if (joined) return joined;
    }
  } catch (_) {
    /* The server already sent a plain sentence. */
  }
  return text;
}

function setCorrectionsMsg(text, kind = "info") {
  if (!correctionsMsg) return;
  const message = String(text || "").trim();
  correctionsMsg.className = "form-msg";
  correctionsMsg.setAttribute("role", "status");
  if (!message) {
    correctionsMsg.textContent = "";
    return;
  }
  const wait = kind === "wait" || (kind === "auto" && message.includes("שיחה חיה"));
  const error = kind === "error" || (kind === "auto" && !wait);
  if (wait || error) {
    const body = wait && message.includes("—")
      ? message.split("—").slice(1).join("—").trim()
      : message;
    correctionsMsg.classList.add(wait ? "is-wait" : "is-error");
    correctionsMsg.setAttribute("role", "alert");
    correctionsMsg.innerHTML = `
      <span class="form-msg-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          ${
            wait
              ? '<path d="M7 3h3l1.4 3.6-1.8 1.4a11 11 0 0 0 5.4 5.4L16.4 12 20 13.4V17a2 2 0 0 1-2 2A15 15 0 0 1 5 6a2 2 0 0 1 2-3z"/><path d="M15 4.5h5M17.5 2v5"/>'
              : '<circle cx="12" cy="12" r="8"/><path d="M12 8v5"/><path d="M12 16h.01"/>'
          }
        </svg>
      </span>
      <span class="form-msg-copy">
        <strong>${wait ? "שיחה חיה" : "הפעולה נעצרה"}</strong>
        <span>${escapeHtml(body || message)}</span>
      </span>`;
    return;
  }
  correctionsMsg.textContent = message;
}
const asrTrainStatus = document.getElementById("asrTrainStatus");
const asrTrainBtn = document.getElementById("asrTrainBtn");
const asrAdapterClearBtn = document.getElementById("asrAdapterClearBtn");
const serverRestartBtn = document.getElementById("serverRestartBtn");
const serverRestartReason = document.getElementById("serverRestartReason");
let restartWait = false;
const insightsResults = document.getElementById("insightsResults");
const problemsResults = document.getElementById("problemsResults");

const callDetailDialog = document.getElementById("callDetailDialog");
const callDetailTitle = document.getElementById("callDetailTitle");
const callDetailMeta = document.getElementById("callDetailMeta");
const callDetailAudio = document.getElementById("callDetailAudio");
const callDetailSpeakers = document.getElementById("callDetailSpeakers");
const callDetailRaw = document.getElementById("callDetailRaw");
const callDetailRetranscribeStatus = document.getElementById("callDetailRetranscribeStatus");
const callDetailDeltas = document.getElementById("callDetailDeltas");
const retranscribeBtn = document.getElementById("retranscribeBtn");
const summarizeCallBtn = document.getElementById("summarizeCallBtn");
const callDetailSummary = document.getElementById("callDetailSummary");
const callDetailTika = document.getElementById("callDetailTika");
const contextMarksBtn = document.getElementById("contextMarksBtn");
const weakSentencesBtn = document.getElementById("weakSentencesBtn");
let weakSentencesFirst = false;
let draftScoreTimer = null;
let draftScoreToken = 0;
const trainEvalBtn = document.getElementById("trainEvalBtn");
const goldStandardBtn = document.getElementById("goldStandardBtn");
const compareElevenBtn = document.getElementById("compareElevenBtn");
const tikaContactBtn = document.getElementById("tikaContactBtn");
const saveContactBtn = document.getElementById("saveContactBtn");
const contactSuggestBox = document.getElementById("callContactSuggest");
const contactSuggestLead = document.getElementById("callContactLead");
const contactNameInput = document.getElementById("callContactName");
const contactCompanyInput = document.getElementById("callContactCompany");
const contactCustomerInput = document.getElementById("callContactCustomer");
const contactTikaCustomerLabel = document.getElementById("callContactTikaCustomerLabel");
const contactTikaCustomer = document.getElementById("callContactTikaCustomer");
const contactPhoneInput = document.getElementById("callContactPhone");
const contactNotesInput = document.getElementById("callContactNotes");
const contactSaveBtn = document.getElementById("callContactSaveBtn");
const contactSuggestStatus = document.getElementById("callContactStatus");
let contactSuggestToken = 0;
const exportTranscriptBtn = document.getElementById("exportTranscriptBtn");
const shareCallBtn = document.getElementById("shareCallBtn");
const speakerFocusBtn = document.getElementById("speakerFocusBtn");
const speakerFocusStatus = document.getElementById("speakerFocusStatus");
const SPEAKER_FOCUS_KEY = "hlb-speaker-focus";
const shareLinkRow = document.getElementById("shareLinkRow");
const shareLink = document.getElementById("shareLink");
const copyShareBtn = document.getElementById("copyShareBtn");
const logoutBtn = document.getElementById("logoutBtn");
const authUserLabel = document.getElementById("authUserLabel");
const usersResults = document.getElementById("usersResults");
const usersMsg = document.getElementById("usersMsg");
const userCreateForm = document.getElementById("userCreateForm");
const PUBLIC_SHARE_ORIGIN = "http://15.19.16.101:8000";

function tabFromLocation() {
  const hash = (location.hash || "").replace(/^#/, "").trim();
  if (hash) return hash;
  const params = new URLSearchParams(location.search);
  return (params.get("tab") || "calls").trim() || "calls";
}

function activateTab(tabName, { updateHash = true } = {}) {
  let tab = tabName || "calls";
  let btn = document.querySelector(`.tab[data-tab="${tab}"]`);
  if (!btn || (!isAdmin() && btn.hasAttribute("data-admin-only"))) {
    tab = "calls";
    btn = document.querySelector('.tab[data-tab="calls"]');
  }
  if (!btn) return;
  document.querySelectorAll(".tab").forEach((b) => {
    const on = b === btn;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    const active = panel.id === `panel-${tab}`;
    panel.classList.toggle("active", active);
    if (!isAdmin() && panel.hasAttribute("data-admin-only")) {
      panel.hidden = true;
      return;
    }
    panel.hidden = !active;
  });
  if (updateHash && location.hash.replace(/^#/, "") !== tab) {
    history.replaceState(null, "", `#${tab}`);
  }
  if (tab === "corrections") loadCorrections();
  if (tab === "users" && isAdmin()) loadUsers();
  if (tab === "pbx" && isAdmin()) loadExtensionAliases();
  if (tab === "storage" && isAdmin()) loadStorage();
}

function applyRoleUi() {
  const role = state.user?.role || "read";
  document.body.classList.toggle("role-admin", role === "admin");
  document.body.classList.toggle("role-read", role !== "admin");
  if (authUserLabel && state.user) {
    authUserLabel.hidden = false;
    const roleHe = role === "admin" ? "ניהול" : "קריאה";
    authUserLabel.textContent = `${state.user.username} · ${roleHe}`;
  }
  if (role !== "admin") {
    document.querySelectorAll(".tab[data-admin-only], .panel[data-admin-only]").forEach((el) => {
      el.hidden = true;
    });
    activateTab("calls");
    return;
  }
  document.querySelectorAll(".tab[data-admin-only]").forEach((el) => {
    el.hidden = false;
  });
  activateTab(tabFromLocation());
}
let activeCallDetailId = "";
let activeCallDetail = null;
let activeDeltas = [];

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
    const options = [...(conf.options || [])];
    if (value != null && value !== "" && !options.map(String).includes(String(value))) {
      options.unshift(String(value));
    }
    for (const opt of options) {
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

function syncDisplayTimezone(from) {
  const tz =
    from?.flat?.display_timezone ||
    from?.groups?.models?.display_timezone ||
    from?.display_timezone ||
    "";
  if (tz) state.displayTimezone = tz;
}

async function loadSettings() {
  if (!isAdmin()) return;
  const res = await apiFetch("/api/admin/settings");
  const data = await res.json();
  state.settings = data;
  state.meta = data.meta;
  syncDisplayTimezone(data);
  renderSettingsForms();
}

async function saveGroup(group, form, msgEl) {
  if (!isAdmin()) {
    msgEl.textContent = "אין הרשאת ניהול.";
    return;
  }
  msgEl.textContent = "שומר…";
  const values = collectForm(form);
  const res = await apiFetch("/api/admin/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values }),
  });
  if (!res.ok) {
    msgEl.textContent = res.status === 403 ? "אין הרשאת ניהול." : "שמירה נכשלה";
    return;
  }
  const data = await res.json();
  state.settings = data;
  state.meta = data.meta;
  syncDisplayTimezone(data);
  renderSettingsForms();
  msgEl.textContent = "נשמר בהצלחה";
  const callsForm = document.getElementById("callsSearch");
  if (callsForm) searchCalls(callsForm);
  if (activeCallDetail) renderCallDetail(activeCallDetail, activeCallDetailId);
}

async function loadDashboard() {
  const res = await apiFetch("/api/admin/dashboard");
  const data = await res.json();
  syncDisplayTimezone(data);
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

function speakerLabel(speaker, names) {
  const given = names && names[speaker];
  if (given) return given;
  if (speaker === "caller") return "לקוח";
  if (speaker === "agent") return "נציג";
  return "משולב";
}

function formatExportClock(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const whole = Math.floor(total);
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const frac = Math.round((total - whole) * 10);
  const mmss = `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${frac}`;
  return h > 0 ? `${String(h).padStart(2, "0")}:${mmss}` : mmss;
}

function formatSrtClock(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const ms = Math.round((total % 1) * 1000);
  const whole = Math.floor(total);
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

function transcriptExportTurns(call = activeCallDetail) {
  const turns = Array.isArray(call?._turns) ? call._turns : [];
  if (turns.length) {
    return turns
      .map((t) => ({
        speaker: t.speaker || "mixed",
        text: (t.text || "").trim(),
        t0: t.t0,
        t1: t.t1,
      }))
      .filter((t) => t.text);
  }
  const text =
    call?.text || call?.final_text || call?.partial_text || call?.transcript || "";
  return text.trim()
    ? [{ speaker: "mixed", text: text.trim(), t0: null, t1: null }]
    : [];
}

function buildTranscriptExport(format = "txt") {
  const call = activeCallDetail || {};
  const id = activeCallDetailId || call.call_id || call.id || "call";
  const turns = transcriptExportTurns(call);
  if (!turns.length) return null;

  if (format === "json") {
    return {
      filename: `${id}-transcript.json`,
      mime: "application/json;charset=utf-8",
      body: JSON.stringify(
        {
          call_id: id,
          started_at: call.started_at || "",
          channel: call.channel || "",
          speakers: [...new Set(turns.map((t) => t.speaker))],
          turns: turns.map((t) => ({
            speaker: t.speaker,
            speaker_label: speakerLabel(t.speaker, call.speaker_names),
            t0: t.t0,
            t1: t.t1,
            text: t.text,
          })),
        },
        null,
        2
      ),
    };
  }

  if (format === "srt") {
    const body = turns
      .map((t, index) => {
        const t0 = Number(t.t0);
        const t1 = Number(t.t1);
        const start = Number.isFinite(t0) ? t0 : index;
        const end = Number.isFinite(t1) && t1 > start ? t1 : start + Math.max(1.5, t.text.length / 12);
        return `${index + 1}\n${formatSrtClock(start)} --> ${formatSrtClock(end)}\n[${speakerLabel(t.speaker, call.speaker_names)}] ${t.text}\n`;
      })
      .join("\n");
    return {
      filename: `${id}-transcript.srt`,
      mime: "application/x-subrip;charset=utf-8",
      body,
    };
  }

  const header = [
    `שיחה: ${id}`,
    call.started_at ? `זמן: ${formatDateTime(call.started_at)}` : "",
    call.channel ? `ערוץ: ${call.channel}` : "",
    "תמליל עם הפרדת דוברים",
    "",
  ]
    .filter((line, index, arr) => line || arr[index + 1] !== "")
    .join("\n");
  const body = turns
    .map((t) => {
      const when =
        t.t0 != null
          ? `[${formatExportClock(t.t0)}${t.t1 != null ? ` → ${formatExportClock(t.t1)}` : ""}] `
          : "";
      return `${when}${speakerLabel(t.speaker, call.speaker_names)}\n${t.text}\n`;
    })
    .join("\n");
  return {
    filename: `${id}-transcript.txt`,
    mime: "text/plain;charset=utf-8",
    body: `${header}\n${body}`.trim() + "\n",
  };
}

function downloadTranscriptExport(format = "txt") {
  const payload = buildTranscriptExport(format);
  if (!payload) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "אין תמליל לייצוא.";
    }
    return;
  }
  const blob = new Blob([payload.body], { type: payload.mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = payload.filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = `יוצא תמליל עם הפרדת דוברים · ${payload.filename}`;
  }
}

function isExternalPhone(value) {
  const digits = String(value || "").replace(/\D+/g, "");
  return digits.length >= 9;
}

function externalPhone(call) {
  const source = String((call && call.source_phone) || "").trim();
  return isExternalPhone(source) ? source : "";
}

function isGenericCustomerName(name) {
  return /^לקוח\s+\d+$/.test(String(name || "").trim());
}

function looksLikeAsrGarbageName(name) {
  const n = String(name || "").trim();
  if (!n || isGenericCustomerName(n)) return true;
  if (n.includes("לא מזוהה")) return true;
  if (n.split(/\s+/).length > 4) return true;
  // Common ASR garble from line prompts / bad speaker ID (not a CRM contact).
  if (/מחובר|מחוברת|אצטטל|ממוכשב|נתכם|אכתב|לא זוכר/.test(n)) return true;
  return false;
}

function isIdentifiedCustomer(call) {
  const name = String((call && call.customer_name) || "").trim();
  // Generic / ASR-guessed labels are not a real contact — show the external number.
  if (!name || looksLikeAsrGarbageName(name)) return false;
  return true;
}

function applyExtensionSpeakerNames(call) {
  const names = { ...(call.speaker_names || {}) };
  const localAlias = String(call.extension_alias || "").trim();
  const remoteAlias = String(call.remote_alias || "").trim();
  const source = String(call.source_phone || "").trim();
  const ext = String(call.extension || "").trim();
  const phone = externalPhone(call);
  const internalPeer = /^\d{2,5}$/.test(source) && source !== ext;
  // Monitored on the local desk: agent = local extension, caller = remote party.
  if (localAlias) names.agent = localAlias;
  if (remoteAlias) names.caller = remoteAlias;
  else if (isIdentifiedCustomer(call)) names.caller = String(call.customer_name).trim();
  else if (phone) names.caller = phone;
  else if (internalPeer) names.caller = `שלוחה ${source}`;
  call.speaker_names = names;
  return call;
}

function resolveCallTitle(call, fallbackId) {
  if (isIdentifiedCustomer(call)) return customerLabel(call);
  const phone = externalPhone(call);
  if (phone) return phone;
  const remote = remotePartyLabel(call);
  if (remote) return remote;
  const alias = String(call.extension_alias || "").trim();
  if (alias) return alias;
  return (
    call.caller ||
    call.source_phone ||
    call.channel ||
    fallbackId ||
    ""
  );
}

function alignScoreToken(text) {
  return String(text || "")
    .replace(/[^\u0590-\u05FF\u0400-\u04FF0-9A-Za-z]+/g, "")
    .toLowerCase();
}

function scoreTokensMatch(left, right) {
  const a = alignScoreToken(left);
  const b = alignScoreToken(right);
  if (!a || !b) return false;
  if (a === b) return true;
  if (Math.min(a.length, b.length) >= 3 && (a.includes(b) || b.includes(a))) return true;
  if (Math.abs(a.length - b.length) > 2) return false;
  const prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i += 1) {
    const curr = [i];
    for (let j = 1; j <= b.length; j += 1) {
      curr[j] = Math.min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    for (let j = 0; j < curr.length; j += 1) prev[j] = curr[j];
  }
  return prev[b.length] <= 1;
}

function scoreNumber(value) {
  if (value == null || value === "") return null;
  const num = Number(value);
  return Number.isFinite(num) ? num : null;
}

function turnScoreFields(seg) {
  return {
    consistency: scoreNumber(seg?.consistency),
    asr_confidence: scoreNumber(seg?.asr_confidence),
    asr_confidence_mean: scoreNumber(seg?.asr_confidence_mean),
    asr_words: Array.isArray(seg?.asr_words) ? seg.asr_words : [],
    asr_manual: Boolean(seg?.asr_manual),
  };
}

function mergeTurnScores(target, seg, { replace = false } = {}) {
  const next = turnScoreFields(seg);
  if (replace) {
    Object.assign(target, next);
    return target;
  }
  if (next.consistency != null) {
    target.consistency =
      target.consistency == null ? next.consistency : Math.min(target.consistency, next.consistency);
  }
  if (next.asr_confidence != null) {
    target.asr_confidence =
      target.asr_confidence == null
        ? next.asr_confidence
        : Math.min(target.asr_confidence, next.asr_confidence);
  }
  if (next.asr_confidence_mean != null) {
    target.asr_confidence_mean =
      target.asr_confidence_mean == null
        ? next.asr_confidence_mean
        : (Number(target.asr_confidence_mean) + next.asr_confidence_mean) / 2;
  }
  target.asr_words = [...(target.asr_words || []), ...(next.asr_words || [])];
  target.asr_manual = Boolean(target.asr_manual || next.asr_manual);
  return target;
}

function asrFromChunk(turn, chunk) {
  const words = Array.isArray(turn?.asr_words) ? turn.asr_words : [];
  if (!words.length) return turnScoreFields(turn);
  const keys = String(chunk || "")
    .split(/\s+/)
    .map(alignScoreToken)
    .filter(Boolean);
  const unused = words.slice();
  const kept = [];
  for (const key of keys) {
    const index = unused.findIndex((word) => scoreTokensMatch(word?.text, key));
    if (index >= 0) kept.push(unused.splice(index, 1)[0]);
  }
  const pool = kept.length ? kept : words.filter((word) => String(chunk || "").includes(String(word?.text || "")));
  const probs = pool
    .map((word) => Number(word?.probability))
    .filter((value) => Number.isFinite(value));
  if (!probs.length) return { ...turnScoreFields(turn), asr_words: pool };
  return {
    consistency: scoreNumber(turn?.consistency),
    asr_confidence: Math.min(...probs),
    asr_confidence_mean: probs.reduce((sum, value) => sum + value, 0) / probs.length,
    asr_words: pool,
    asr_manual: Boolean(turn?.asr_manual),
  };
}

function meterLevel(score) {
  if (score == null) return "missing";
  if (score < 0.5) return "low";
  if (score < 0.75) return "mid";
  return "high";
}

function asrWeakMarks(turn) {
  return Array.isArray(turn?.asr_weak) ? turn.asr_weak.filter((mark) => String(mark?.text || "").trim()) : [];
}

function mergeAsrWeak(left, right) {
  const out = [];
  const seen = new Set();
  for (const mark of [...asrWeakMarks({ asr_weak: left }), ...asrWeakMarks({ asr_weak: right })]) {
    const text = String(mark.text || "").trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    out.push(mark);
  }
  return out;
}

function asrWeakHint(turn) {
  const marks = asrWeakMarks(turn);
  if (!marks.length) return "";
  return marks
    .map((mark) => {
      const pct = Math.round(Number(mark.probability || 0) * 100);
      return `${mark.text} (${pct}%)`;
    })
    .join(", ");
}

function highlightAsrWeak(html, marks, escapeHtml, options = {}) {
  let out = String(html || "");
  const items = asrWeakMarks({ asr_weak: marks }).sort(
    (left, right) => String(right.text || "").length - String(left.text || "").length
  );
  for (const item of items) {
    const needle = escapeHtml(item.text).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (!needle) continue;
    const re = new RegExp(`(?<![\\u0590-\\u05FF])${needle}(?![\\u0590-\\u05FF])`, "g");
    const want = Number.isFinite(Number(item.occurrence)) ? Number(item.occurrence) : 0;
    let seen = 0;
    out = out.replace(re, (match, offset, whole) => {
      const before = whole.slice(0, offset);
      if (before.lastIndexOf("<") > before.lastIndexOf(">")) return match;
      const open = (before.match(/<mark\b/g) || []).length;
      const close = (before.match(/<\/mark>/g) || []).length;
      if (open > close) return match;
      if (seen++ !== want) return match;
      const pct = Math.round(Number(item.probability || 0) * 100);
      const choices = (Array.isArray(item.alts) ? item.alts : item.alt ? [item.alt] : [])
        .map((choice) => String(choice || "").trim())
        .filter(Boolean)
        .slice(0, 4);
      const title = choices.length
        ? `ודאות Whisper ל«${item.text}»: ${pct}%. הצעות: ${choices.join(" · ")}`
        : `ודאות Whisper ל«${item.text}»: ${pct}%. המילה הזו מורידה את ציון המשפט.`;
      const approveRole = options.fill ? "suggest" : "approve";
      const alts = choices
        .map((choice) => {
          const label = `<span class="loose-alt">${escapeHtml(choice)}</span>`;
          if (!options.approve) return label;
          return `${label}<button type="button" class="loose-approve" data-role="${approveRole}" data-from="${escapeHtml(
            item.text
          )}" data-to="${escapeHtml(choice)}" title="אשר הצעה" aria-label="אשר הצעה ${escapeHtml(choice)}">✓</button>`;
        })
        .join("");
      return `<mark class="asr-weak" title="${escapeHtml(title)}">${match}<span class="asr-weak-pct">${pct}%</span></mark>${alts}`;
    });
  }
  return out;
}

function sentenceMeterMarkup(kind, turn) {
  const isAsr = kind === "asr";
  const score = isAsr ? scoreNumber(turn?.asr_confidence) : scoreNumber(turn?.consistency);
  const manual = isAsr && turn?.asr_manual;
  const label = isAsr ? "ודאות ASR" : "קונסיסטנטיות";
  const pct = manual ? "נערך ידנית" : score == null ? "—" : `${Math.round(score * 100)}%`;
  const width = manual || score == null ? 0 : Math.max(4, Math.round(score * 100));
  const level = manual ? "manual" : meterLevel(score);
  const weakHint = isAsr ? asrWeakHint(turn) : "";
  const hint = isAsr
    ? manual
      ? "המשפט הוחלף ידנית. ודאות Whisper נשארת של הדיבוב המקורי."
      : score == null
        ? "אין עדיין ציון ודאות מהדיבוב המקורי."
        : weakHint
          ? `ודאות Whisper לדיבוב המקורי: ${Math.round(score * 100)}%. הציון יורד בגלל ${weakHint}.`
          : `ודאות Whisper לדיבוב המקורי: ${Math.round(score * 100)}%. מילה חלשה מורידה את המחוון.`
    : score == null
      ? "אין עדיין ציון קונסיסטנטיות."
      : `התאמת המשפט להקשר השיחה: ${Math.round(score * 100)}%.`;
  return `<button type="button" class="sentence-meter is-${level}${manual ? " is-manual" : ""}" data-role="sentence-meter" data-meter="${kind}" title="${escapeHtml(hint)}" aria-label="${escapeHtml(`${label} ${pct}`)}">
    <span class="sentence-meter-label">${label}</span>
    <span class="sentence-meter-bar" aria-hidden="true"><span class="sentence-meter-fill" style="width:${width}%"></span></span>
    <span class="sentence-meter-pct">${pct}</span>
  </button>`;
}

function sentenceMetersMarkup(turn) {
  return `<div class="sentence-meters" data-role="sentence-meters">${sentenceMeterMarkup("consistency", turn)}${sentenceMeterMarkup("asr", turn)}</div>`;
}

function turnIsWeak(turn) {
  const consistency = scoreNumber(turn?.consistency);
  const asr = scoreNumber(turn?.asr_confidence);
  return (consistency != null && consistency < 0.6) || (asr != null && asr < 0.55);
}

function paintTurnMeters(article, turn) {
  const host = article?.querySelector('[data-role="sentence-meters"]');
  if (!host || !turn) return;
  host.outerHTML = sentenceMetersMarkup(turn);
  article.classList.toggle("is-weak", turnIsWeak(turn));
}

function renderCallDetail(call, callId, options = {}) {
  call.speaker_names = speakerNamesFromCall(call);
  applyExtensionSpeakerNames(call);
  const id = call.call_id || call.id || callId;
  activeCallDetailId = id;
  callDetailTitle.textContent = resolveCallTitle(call, id);
  callDetailMeta.textContent = [
    formatDateTime(call.started_at),
    extensionLabel(call),
    partyLabel(call),
    call.subject || "",
    call.status || "",
    call.vibe_label || "",
    (call.speakers || []).map((s) => speakerLabel(s, call.speaker_names)).join(" · "),
    call.consistency != null ? `קונסיסטנטיות ${Math.round(Number(call.consistency) * 100)}%` : "",
    call.asr_confidence != null ? `ודאות ASR ${Math.round(Number(call.asr_confidence) * 100)}%` : "",
    call.tika_blocked ? "טיקה לא קיבלה את השיחה כי הקונסיסטנטיות נמוכה" : "",
  ]
    .filter(Boolean)
    .join(" · ");

  if (callDetailSummary) {
    const summary = String(call.summary || "").trim();
    callDetailSummary.hidden = !summary;
    callDetailSummary.textContent = summary;
  }
  renderCallTika(call);
  if (summarizeCallBtn) {
    const hasText = Boolean(
      (Array.isArray(call.segments) && call.segments.some((s) => (s.text || "").trim())) ||
        (call.text || call.final_text || call.transcript || "").trim()
    );
    summarizeCallBtn.disabled = !hasText;
    summarizeCallBtn.title = hasText
      ? "סיכום 3 שורות · Qwen4 (OpenRouter) · נפילה ל-Gemini"
      : "אין תמליל לסיכום";
  }

  const audio = call.audio || {};
  const kinds = [
    ["mixed", "הקלטה מלאה"],
    ["caller", call.speaker_names?.caller || "ערוץ לקוח"],
    ["agent", call.speaker_names?.agent || "ערוץ נציג"],
  ];
  const hasAudio = Boolean(audio.mixed || audio.caller || audio.agent);
  if (retranscribeBtn) {
    retranscribeBtn.disabled = !hasAudio;
    retranscribeBtn.title = hasAudio
      ? "תמלול מחדש לפי ערוץ לקוח/נציג"
      : "אין הקלטה מקומית לתמלול מחדש";
  }
  const hasTranscript = Boolean(
    (Array.isArray(call.segments) && call.segments.some((s) => (s.text || "").trim())) ||
      (call.text || call.final_text || call.partial_text || call.transcript || "").trim()
  );
  if (contextMarksBtn) {
    contextMarksBtn.disabled = !hasTranscript;
    contextMarksBtn.title = hasTranscript
      ? "סמן מילים עם קשר רופף לשאר השיחה"
      : "אין תמליל לבדיקת קונטקסט";
  }
  paintTrainEval(call.train_eval);
  if (tikaContactBtn) {
    const phone = externalPhone(call);
    tikaContactBtn.disabled = !phone;
    tikaContactBtn.title = phone
      ? `שאילתת איש קשר בטיקה לפי ${phone}`
      : "אין מספר חיצוני לשאילתה";
  }
  if (saveContactBtn) {
    const phone = externalPhone(call);
    saveContactBtn.disabled = !phone;
    saveContactBtn.title = phone
      ? "הצע ושמור איש קשר מהשיחה"
      : "אין מספר חיצוני לשמירה";
  }
  if (options.reloadContact !== false) loadContactSuggestion(id);
  if (exportTranscriptBtn) {
    exportTranscriptBtn.disabled = !hasTranscript;
    exportTranscriptBtn.title = hasTranscript
      ? "ייצוא TXT / SRT / JSON עם הפרדת דוברים"
      : "אין תמליל לייצוא";
  }
  renderShareLink(call);
  if (!options.keepAudio) {
    callDetailAudio.innerHTML =
      kinds
        .filter(([k]) => audio[k])
        .map(([k, label]) =>
          callPlayerMarkup(
            label,
            `/api/calls/${encodeURIComponent(id)}/audio/${k}`
          )
        )
        .join("") ||
      `<p class="live-empty">אין הקלטה מקומית לשיחה זו.</p>`;
    bindCallPlayers(callDetailAudio);
  }

  const segments = Array.isArray(call.segments) ? call.segments : [];
  if (segments.length) {
    const turns = [];
    for (const seg of segments) {
      const speaker = seg.speaker || "mixed";
      const text = (seg.text || "").trim();
      if (!text) continue;
      const last = turns[turns.length - 1];
      const isFinal = !!seg.final;
      const reviewed = seg.source === "correction";
      const loose = reviewed || !Array.isArray(seg.loose) ? [] : seg.loose;
      const reviewedText = reviewed ? text : "";
      const scores = turnScoreFields(seg);
      const asrWeak = asrWeakMarks(seg);
      const gap =
        last && seg.t0 != null && last.t1 != null
          ? Number(seg.t0) - Number(last.t1)
          : 0;
      const combinedDur =
        last && seg.t1 != null && last.t0 != null
          ? Number(seg.t1) - Number(last.t0)
          : 0;
      const combinedChars = last ? `${last.text} ${text}`.trim().length : 0;
      const keepTogether =
        last &&
        last.speaker === speaker &&
        gap < 0.8 &&
        combinedDur <= 8 &&
        combinedChars <= 140;
      if (keepTogether) {
        if (!isFinal && !last.final) {
          last.text = text;
          last.t1 = seg.t1 ?? last.t1;
          last.loose = loose;
          last.asr_weak = asrWeak;
          last.reviewedText = reviewedText;
          last.source_text = seg.source_text || "";
          last.source_language = seg.source_language || "";
          mergeTurnScores(last, scores, { replace: true });
        } else if (isFinal && last.final) {
          last.text = `${last.text} ${text}`.trim();
          last.t1 = seg.t1 ?? last.t1;
          last.loose = mergeLoose(last.loose, loose);
          last.asr_weak = mergeAsrWeak(last.asr_weak, asrWeak);
          last.reviewedText = [last.reviewedText, reviewedText].filter(Boolean).join(" ");
          last.source_text = [last.source_text, seg.source_text].filter(Boolean).join(" ");
          last.source_language = last.source_language || seg.source_language || "";
          mergeTurnScores(last, scores);
        } else if (isFinal && !last.final) {
          last.text = text;
          last.final = true;
          last.t1 = seg.t1 ?? last.t1;
          last.loose = loose;
          last.asr_weak = asrWeak;
          last.reviewedText = reviewedText;
          last.source_text = seg.source_text || "";
          last.source_language = seg.source_language || "";
          mergeTurnScores(last, scores, { replace: true });
        } else {
          turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal, loose, asr_weak: asrWeak, reviewedText, source_text: seg.source_text || "", source_language: seg.source_language || "", ...scores });
        }
      } else {
        turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal, loose, asr_weak: asrWeak, reviewedText, source_text: seg.source_text || "", source_language: seg.source_language || "", ...scores });
      }
    }
    for (const turn of turns) {
      const reviewedText = String(turn.reviewedText || "");
      if (!reviewedText || !Array.isArray(turn.loose)) continue;
      turn.loose = turn.loose.filter((mark) => {
        const token = String(typeof mark === "string" ? mark : mark?.text || "").trim();
        return token && !reviewedText.includes(token);
      });
    }
    const shownTurns = splitLongTurns(turns);
    activeCallDetail = { ...call, _turns: shownTurns };
    stopTurnPlayback();
    const order = shownTurns.map((_, index) => index);
    if (weakSentencesFirst) {
      order.sort((left, right) => {
        const weakDelta = Number(turnIsWeak(shownTurns[right])) - Number(turnIsWeak(shownTurns[left]));
        if (weakDelta) return weakDelta;
        const leftScore = Math.min(
          scoreNumber(shownTurns[left].consistency) ?? 1,
          scoreNumber(shownTurns[left].asr_confidence) ?? 1
        );
        const rightScore = Math.min(
          scoreNumber(shownTurns[right].consistency) ?? 1,
          scoreNumber(shownTurns[right].asr_confidence) ?? 1
        );
        return leftScore - rightScore;
      });
    }
    const translatedNote = shownTurns.some((turn) => turn.source_language === "ru")
      ? `<p class="translate-note">התמליל תורגם מרוסית לעברית.</p>`
      : "";
    callDetailSpeakers.innerHTML = translatedNote + order
      .map((index) => {
        const t = shownTurns[index];
        const source = "";
        return `
        <article class="speaker-turn ${t.speaker}${turnIsWeak(t) ? " is-weak" : ""}" tabindex="-1" data-turn-index="${index}" data-t0="${t.t0 ?? ""}" data-t1="${t.t1 ?? ""}">
          <div class="who-row">
            <div class="who">${speakerLabel(t.speaker, call.speaker_names)}${t.t0 != null ? ` · ${Number(t.t0).toFixed(1)}s` : ""} · לחיצה לתיקון</div>
            <div class="turn-play-group">
              ${speakerSwapMarkup(t, call.speaker_names)}
              <button type="button" class="turn-play" data-role="play" aria-label="השמע תור" title="השמע תור">▶</button>
              <button type="button" class="turn-play turn-play-to-end" data-role="play-to-end" aria-label="השמע עד הסוף" title="השמע עד סוף השיחה">▶|</button>
            </div>
          </div>
          ${turnSeekMarkup(t)}
          <p dir="auto">${highlightAsrWeak(highlightLoose(t.text, t.loose, escapeHtml, { approve: true }), t.asr_weak, escapeHtml, { approve: true })}</p>
          ${source}
          ${sentenceMetersMarkup(t)}
        </article>`;
      })
      .join("");
  } else {
    const text =
      call.text || call.final_text || call.partial_text || call.transcript || "";
    activeCallDetail = { ...call, _turns: [] };
    callDetailSpeakers.innerHTML = text
      ? `<article class="speaker-turn mixed"><div class="who">משולב</div><p dir="auto">${escapeHtml(text)}</p></article>`
      : `<p class="live-empty">אין תמליל עדיין.</p>`;
  }
  callDetailRaw.textContent =
    call.text || call.final_text || call.partial_text || call.transcript || "";
  if (callDetailDeltas && !activeDeltas.length) {
    callDetailDeltas.hidden = true;
    callDetailDeltas.innerHTML = "";
  }
  startKaraokeSync();
}

function renderDeltas(payload) {
  if (!callDetailDeltas) return;
  activeDeltas = Array.isArray(payload?.deltas) ? payload.deltas : [];
  if (!activeDeltas.length) {
    callDetailDeltas.hidden = false;
    callDetailDeltas.innerHTML = `<p class="live-empty">אין פערי תמלול מול ElevenLabs.</p>`;
    return;
  }
  const audioKind = payload?.elevenlabs_audio_kind
    ? ` · נשלח ל-ElevenLabs: ${payload.elevenlabs_audio_kind}`
    : "";
  callDetailDeltas.hidden = false;
  callDetailDeltas.innerHTML = `
    <header class="panel-head" style="padding:0">
      <div>
        <h3 style="margin:0">פערים מול Scribe v3 · ${activeDeltas.length}${audioKind}</h3>
        <p style="margin:0.25rem 0 0">האזן ±5 שניות, בחר גרסה או כתוב תיקון ידני לאימון.</p>
      </div>
    </header>
    ${activeDeltas
      .map((d, index) => {
        const audioSrc = `/api/calls/${encodeURIComponent(activeCallDetailId)}/delta-audio?t0=${encodeURIComponent(d.listen_t0)}&t1=${encodeURIComponent(d.listen_t1)}`;
        return `
      <article class="delta-card ${d.status === "resolved" ? "resolved" : ""}" data-delta-index="${index}">
        <div class="delta-meta">${speakerLabel(d.speaker, activeCallDetail?.speaker_names)} · ${Number(d.t0).toFixed(1)}–${Number(d.t1).toFixed(1)}s · האזנה ${Number(d.listen_t0).toFixed(1)}–${Number(d.listen_t1).toFixed(1)}s</div>
        <div class="delta-options">
          <div class="delta-option">
            <div class="tag">שלנו (Whisper)</div>
            <div dir="auto">${escapeHtml(d.ours || "—")}</div>
          </div>
          <div class="delta-option">
            <div class="tag">ElevenLabs Scribe v3</div>
            <div dir="auto">${escapeHtml(d.theirs || "—")}</div>
          </div>
          <label class="delta-option">
            <div class="tag">תיקון ידני</div>
            <textarea dir="auto" data-role="custom" rows="2" placeholder="למשל: טרוט שלום">${escapeHtml(d.custom || "")}</textarea>
          </label>
        </div>
        <div class="delta-actions">
          <audio controls preload="metadata" src="${audioSrc}"></audio>
          <button type="button" class="primary-btn" data-choice="ours" ${d.ours ? "" : "disabled"}>שלנו מדויק</button>
          <button type="button" class="ghost-btn" data-choice="theirs" ${d.theirs ? "" : "disabled"}>ElevenLabs מדויק</button>
          <button type="button" class="primary-btn" data-choice="custom">שמור תיקון ידני</button>
        </div>
      </article>`;
      })
      .join("")}`;
}

async function compareActiveCallWithEleven() {
  if (!activeCallDetailId || !compareElevenBtn) return;
  compareElevenBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "מריץ ElevenLabs Scribe v3 ומחפש פערים…";
  }
  if (callDetailDeltas) {
    callDetailDeltas.hidden = false;
    callDetailDeltas.innerHTML = `<p class="live-empty">משווה תמלולים…</p>`;
  }
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/compare-elevenlabs`,
      { method: "POST" }
    );
    const detail = await res.text();
    if (!res.ok) throw new Error(detail || `HTTP ${res.status}`);
    const payload = JSON.parse(detail);
    renderDeltas(payload);
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = `נמצאו ${payload.delta_count || 0} פערים מול Scribe v3.`;
    }
  } catch (err) {
    if (callDetailDeltas) {
      callDetailDeltas.hidden = false;
      callDetailDeltas.innerHTML = `<p class="live-empty">ההשוואה נכשלה — בדוק מפתח ElevenLabs.</p>`;
    }
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent =
        err?.message?.slice?.(0, 180) || "השוואת ElevenLabs נכשלה.";
    }
  } finally {
    compareElevenBtn.disabled = false;
  }
}

let turnPlayTimer = null;
let turnPlayAudio = null;
let turnPlayEndedHandler = null;
let turnPlayToken = 0;
let turnPlayPreviewSpeaker = "";
let turnPlayArticle = null;
let turnPlayTick = null;
let turnReviewRate = 1;
let unbindKaraoke = null;

const LONG_TURN_SECONDS = 8;
const LONG_TURN_CHARS = 140;

function splitLongTurns(turns) {
  const out = [];
  for (const turn of turns || []) {
    const pieces = splitLongTurn(turn);
    out.push(...pieces);
  }
  return out;
}

function splitLongTurn(turn) {
  const text = String(turn?.text || "").replace(/\s+/g, " ").trim();
  const t0 = Number(turn?.t0);
  const t1 = Number(turn?.t1);
  const start = Number.isFinite(t0) ? t0 : 0;
  const end = Number.isFinite(t1) && t1 > start ? t1 : start;
  const duration = end - start;
  if (!text || (duration <= LONG_TURN_SECONDS && text.length <= LONG_TURN_CHARS)) return [turn];
  const chunks = reviewChunks(text, duration);
  if (chunks.length < 2) return [turn];
  const weights = chunks.map((chunk) => Math.max(chunk.length, 1));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const parentKey = `${turn.speaker || "mixed"}:${start}:${end}`;
  let cursor = start;
  let consumed = 0;
  return chunks.map((chunk, index) => {
    consumed += weights[index];
    let pieceEnd = end;
    if (index < chunks.length - 1) {
      pieceEnd = start + duration * (consumed / total);
      const remain = chunks.length - index - 1;
      pieceEnd = Math.min(Math.max(pieceEnd, cursor + 0.15), end - 0.15 * remain);
    }
    const piece = {
      ...turn,
      text: chunk,
      t0: Math.round(cursor * 100) / 100,
      t1: Math.round(Math.max(pieceEnd, cursor + 0.05) * 100) / 100,
      parentKey,
      parentT0: start,
      parentT1: end,
      loose: (turn.loose || []).filter((mark) => {
        const token = typeof mark === "string" ? mark : mark?.text;
        return token && chunk.includes(String(token));
      }),
      asr_weak: asrWeakMarks(turn).filter((mark) => chunk.includes(String(mark.text || ""))),
      ...asrFromChunk(turn, chunk),
    };
    cursor = piece.t1;
    return piece;
  }).map((piece, index, pieces) => {
    if (index === pieces.length - 1) piece.t1 = Math.round(end * 100) / 100;
    return piece;
  });
}

function reviewChunks(text, duration) {
  const chunks = [];
  for (const sentence of splitKeep(text, /(?<=[.!?])\s+/)) {
    if (!chunkTooLong(sentence, text, duration)) {
      chunks.push(sentence);
      continue;
    }
    for (const clause of splitKeep(sentence, /(?<=[,،;:])\s+/)) {
      if (chunkTooLong(clause, text, duration)) chunks.push(...wordChunks(clause, text, duration));
      else chunks.push(clause);
    }
  }
  return chunks.length ? chunks : [text];
}

function splitKeep(text, pattern) {
  return String(text || "")
    .split(pattern)
    .map((part) => part.trim())
    .filter(Boolean);
}

function chunkTooLong(chunk, full, duration) {
  const share = duration * (chunk.length / Math.max(full.length, 1));
  return share > LONG_TURN_SECONDS || chunk.length > LONG_TURN_CHARS;
}

function wordChunks(text, full, duration) {
  const words = String(text || "").split(/\s+/).filter(Boolean);
  if (words.length < 2) return [text];
  const chunks = [];
  let current = [];
  for (const word of words) {
    const trial = [...current, word].join(" ");
    if (current.length && chunkTooLong(trial, full, duration)) {
      chunks.push(current.join(" "));
      current = [word];
    } else {
      current.push(word);
    }
  }
  if (current.length) chunks.push(current.join(" "));
  return chunks;
}

function correctionWindow(turn, nextText, silence) {
  if (!turn?.parentKey) {
    return {
      text: silence ? "" : nextText,
      t0: Number(turn?.t0 || 0),
      t1: Number(turn?.t1 || turn?.t0 || 0),
      silence: !!silence,
    };
  }
  const parts = (activeCallDetail?._turns || [])
    .filter((item) => item.parentKey === turn.parentKey)
    .map((item) => (item === turn ? (silence ? "" : nextText) : item.text))
    .map((item) => String(item || "").trim())
    .filter(Boolean);
  return {
    text: parts.join(" "),
    t0: Number(turn.parentT0 || 0),
    t1: Number(turn.parentT1 || turn.parentT0 || 0),
    silence: parts.length === 0,
  };
}

function otherSpeaker(speaker) {
  return speaker === "agent" ? "caller" : "agent";
}

function speakerSwapMarkup(turn, names) {
  if (!isAdmin()) return "";
  const speaker = turn?.speaker;
  if (speaker !== "caller" && speaker !== "agent") return "";
  const next = otherSpeaker(speaker);
  const name = speakerLabel(next, names);
  return `<button type="button" class="turn-swap" data-role="swap-speaker" title="שייך ל${escapeHtml(name)}">החלף דובר</button>`;
}

function speakerSwapWindow(turn) {
  let t0 = Number(turn?.t0 || 0);
  let t1 = Number(turn?.t1 || t0);
  const source = turn?.speaker;
  for (const seg of activeCallDetail?.segments || []) {
    if (String(seg.speaker || "") !== source) continue;
    const s0 = Number(seg.t0 || 0);
    const s1 = Number(seg.t1 || s0);
    const overlap = Math.min(s1, t1) - Math.max(s0, t0);
    if (overlap <= 0.05) continue;
    const mid = (s0 + s1) / 2;
    if (mid >= t0 - 0.02 && mid <= t1 + 0.02) continue;
    if (s0 >= t0) t1 = Math.min(t1, s0 - 0.06);
    else if (s1 <= t1) t0 = Math.max(t0, s1 + 0.06);
  }
  if (!(t1 > t0)) {
    t0 = Number(turn?.t0 || 0);
    t1 = Number(turn?.t1 || t0);
  }
  return { t0, t1 };
}

async function swapTurnSpeaker(article) {
  if (!article || !activeCallDetailId || article.dataset.swapping === "1") return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  if (!turn || (turn.speaker !== "caller" && turn.speaker !== "agent")) return;
  const next = otherSpeaker(turn.speaker);
  const button = article.querySelector('[data-role="swap-speaker"]');
  article.dataset.swapping = "1";
  if (button) button.disabled = true;
  const windowed = speakerSwapWindow(turn);
  try {
    let res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/speaker`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          speaker: next,
          from_speaker: turn.speaker,
          t0: Number(turn.t0 || 0),
          t1: Number(turn.t1 || turn.t0 || 0),
        }),
      }
    );
    if (res.status === 404) {
      res = await apiFetch(
        `/api/calls/${encodeURIComponent(activeCallDetailId)}/corrections`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: turn.text,
            speaker: next,
            from_speaker: turn.speaker,
            t0: windowed.t0,
            t1: windowed.t1,
          }),
        }
      );
    }
    if (!res.ok) throw new Error(await res.text());
    const result = await res.json();
    renderCallDetail(
      {
        ...activeCallDetail,
        text: result.text,
        final_text: result.text,
        transcript: result.text,
        segments: result.segments || [],
        speakers: result.speakers || [],
        audio: result.audio || activeCallDetail.audio || {},
        status: "ended",
      },
      activeCallDetailId
    );
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = `הקטע שויך ל${speakerLabel(next, activeCallDetail?.speaker_names)}.`;
    }
  } catch (_) {
    delete article.dataset.swapping;
    if (button) button.disabled = false;
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "שינוי הדובר נכשל.";
    }
  }
}

function turnSeekMarkup(turn) {
  const t0 = Number(turn?.t0);
  const t1 = Number(turn?.t1);
  if (!Number.isFinite(t0)) return "";
  const end = Number.isFinite(t1) && t1 > t0 ? t1 : t0;
  return `
    <div class="turn-seek" dir="ltr">
      <input class="turn-seek-range" data-role="turn-seek" type="range" min="0" max="1000" value="0" step="1" aria-label="קפיצה לשנייה בקטע" />
      <span class="turn-seek-time" data-role="turn-seek-time">${t0.toFixed(1)} / ${end.toFixed(1)} שנ׳</span>
    </div>`;
}

function turnBounds(article, turn) {
  const t0 = Number(
    article?.querySelector?.('[data-role="t0"]')?.value ?? turn?.t0 ?? article?.dataset?.t0 ?? 0
  );
  let t1 = Number(
    article?.querySelector?.('[data-role="t1"]')?.value ?? turn?.t1 ?? article?.dataset?.t1 ?? t0
  );
  const start = Number.isFinite(t0) ? Math.max(0, t0) : 0;
  if (!Number.isFinite(t1) || t1 <= start) t1 = start + 1.5;
  return { t0: start, t1 };
}

function seekTimeFromControl(article, seek, turn) {
  const { t0, t1 } = turnBounds(article, turn);
  const frac = Math.max(0, Math.min(1, Number(seek?.value || 0) / 1000));
  return t0 + frac * (t1 - t0);
}

function paintTurnSeek(article, time) {
  const seek = article?.querySelector?.("[data-role='turn-seek']");
  const label = article?.querySelector?.("[data-role='turn-seek-time']");
  if (!seek || !article) return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  const { t0, t1 } = turnBounds(article, turn);
  const clamped = Math.max(t0, Math.min(t1, Number(time)));
  const pct = t1 > t0 ? ((clamped - t0) / (t1 - t0)) * 1000 : 0;
  if (!seek.dataset.scrubbing) seek.value = String(Math.round(pct));
  seek.style.setProperty("--pct", `${(pct / 10).toFixed(1)}%`);
  if (label) label.textContent = `${clamped.toFixed(1)} / ${t1.toFixed(1)} שנ׳`;
}

function turnSeekStart(article, turn) {
  const seek = article?.querySelector?.("[data-role='turn-seek']");
  if (!seek || Number(seek.value) <= 0) return null;
  // A segment that played through to its end leaves the slider there.
  // Playing it again should start from the beginning of the segment.
  if (article?.dataset?.turnFinished === "1" || Number(seek.value) >= 990) return null;
  return seekTimeFromControl(article, seek, turn);
}

function finishTurnPlayback(article) {
  if (article) {
    article.dataset.turnFinished = "1";
    const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
    paintTurnSeek(article, turnBounds(article, turn).t0);
  }
  stopTurnPlayback();
}

function stopKaraokeSync() {
  if (typeof unbindKaraoke === "function") {
    try {
      unbindKaraoke();
    } catch (_) {
      /* ignore */
    }
  }
  unbindKaraoke = null;
}

function startKaraokeSync() {
  stopKaraokeSync();
  if (!callDetailAudio || !callDetailSpeakers) return;
  unbindKaraoke = bindMixedAudioKaraoke({
    audioRoot: callDetailAudio,
    speakersRoot: callDetailSpeakers,
    getTurns: () => activeCallDetail?._turns || [],
  });
}

function stopTurnPlayback() {
  turnPlayToken += 1;
  turnPlayPreviewSpeaker = "";
  if (turnPlayTimer) {
    clearInterval(turnPlayTimer);
    clearTimeout(turnPlayTimer);
    turnPlayTimer = null;
  }
  if (turnPlayAudio && turnPlayEndedHandler) {
    try {
      turnPlayAudio.removeEventListener("ended", turnPlayEndedHandler);
    } catch (_) {
      /* ignore */
    }
    turnPlayEndedHandler = null;
  }
  if (turnPlayAudio && turnPlayTick) {
    try {
      turnPlayAudio.removeEventListener("timeupdate", turnPlayTick);
    } catch (_) {
      /* ignore */
    }
  }
  turnPlayTick = null;
  turnPlayArticle = null;
  if (turnPlayAudio) {
    try {
      turnPlayAudio.pause();
    } catch (_) {
      /* ignore */
    }
    turnPlayAudio = null;
  }
  document.querySelectorAll(".turn-play.is-playing, .turn-play.is-buffering").forEach((btn) => {
    btn.classList.remove("is-playing", "is-buffering");
    btn.removeAttribute("aria-busy");
    paintTurnPlayButton(btn, false);
  });
  paintSpeakerFocus();
}

function paintTurnPlayButton(button, playing) {
  if (!button) return;
  const toEnd = button.dataset.role === "play-to-end";
  const speaker = button.dataset.speaker || "";
  const who = speaker
    ? speakerLabel(speaker, activeCallDetail?.speaker_names)
    : "";
  if (playing) {
    const buffering = button.classList.contains("is-buffering");
    button.textContent = buffering ? "…" : "■";
    button.setAttribute("aria-label", buffering ? "טוען את המשפט" : "עצור");
    button.setAttribute("aria-busy", buffering ? "true" : "false");
    button.title = buffering ? "טוען את המשפט" : who ? `עצור · ${who}` : "עצור";
    return;
  }
  button.textContent = toEnd ? "▶|" : "▶";
  const label = toEnd
    ? who
      ? `השמע עד הסוף · ${who}`
      : "השמע עד הסוף"
    : who
      ? `השמע ${who}`
      : "השמע תור";
  button.setAttribute("aria-label", label);
  button.title = label;
}

function speakerFocusEnabled() {
  try {
    return sessionStorage.getItem(SPEAKER_FOCUS_KEY) === "1";
  } catch (_) {
    return false;
  }
}

function setSpeakerFocusEnabled(on) {
  try {
    sessionStorage.setItem(SPEAKER_FOCUS_KEY, on ? "1" : "0");
  } catch (_) {
    /* ignore */
  }
  paintSpeakerFocus();
}

function paintSpeakerFocus(activeSpeaker = "", { missingLeg = false, preview = false } = {}) {
  const on = speakerFocusEnabled();
  if (speakerFocusBtn) {
    speakerFocusBtn.setAttribute("aria-pressed", on ? "true" : "false");
    speakerFocusBtn.title = on
      ? "השמעת תור מערוץ הדובר בלבד"
      : "השמעת תור מההקלטה המשולבת";
  }
  if (!speakerFocusStatus) return;
  const speaker = activeSpeaker || turnPlayPreviewSpeaker;
  if (preview && speaker) {
    speakerFocusStatus.textContent = missingLeg
      ? `השמעה: ערוץ ${speakerLabel(speaker, activeCallDetail?.speaker_names)} חסר`
      : `השמעה: ${speakerLabel(speaker, activeCallDetail?.speaker_names)}`;
    return;
  }
  if (!on) {
    speakerFocusStatus.textContent = "התמקדות כבויה";
    return;
  }
  if (missingLeg) {
    speakerFocusStatus.textContent = "התמקדות: ערוץ הדובר חסר";
    return;
  }
  if (speaker) {
    speakerFocusStatus.textContent = `התמקדות: ${speakerLabel(
      speaker,
      activeCallDetail?.speaker_names
    )}`;
    return;
  }
  speakerFocusStatus.textContent = "התמקדות פעילה";
}

function audioForKind(kind) {
  const audios = [...(callDetailAudio?.querySelectorAll("audio") || [])];
  const srcOf = (audio) => audio.currentSrc || audio.src || "";
  return audios.find((audio) => srcOf(audio).includes(`/audio/${kind}`)) || null;
}

function resolveTurnAudio(speaker, { preferLeg = false } = {}) {
  const audios = [...(callDetailAudio?.querySelectorAll("audio") || [])];
  if (!audios.length) return { audio: null, missingLeg: false };
  const mixed = audioForKind("mixed") || audios[0];
  if (!preferLeg && !speakerFocusEnabled()) return { audio: mixed, missingLeg: false };
  const kind = speaker === "caller" || speaker === "agent" ? speaker : "";
  const leg = kind ? audioForKind(kind) : null;
  if (leg) return { audio: leg, missingLeg: false };
  return { audio: mixed, missingLeg: Boolean(kind) };
}

function playTurnSegment(
  t0,
  t1,
  speaker,
  button,
  { untilEnd = false, restart = false, preferLeg = false, fromTime = null, rate = null } = {}
) {
  const resolved = resolveTurnAudio(speaker, { preferLeg });
  const audio = resolved.audio;
  if (!audio) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "אין הקלטה להשמעת התור.";
    }
    return;
  }
  if (button?.classList.contains("is-playing") && !restart) {
    stopTurnPlayback();
    return;
  }
  stopTurnPlayback();
  const token = turnPlayToken;
  if (preferLeg) turnPlayPreviewSpeaker = speaker || "mixed";
  if (resolved.missingLeg && callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "ערוץ הדובר חסר — מנגן את ההקלטה המשולבת.";
  }
  paintSpeakerFocus(speaker, { missingLeg: resolved.missingLeg, preview: preferLeg });
  const start = Math.max(0, Number(t0) || 0);
  let end = Number(t1);
  if (!Number.isFinite(end) || end <= start) end = start + 1.5;
  // Tiny pad so short greetings are audible without swallowing the next turn.
  const seeked = Number(fromTime);
  const playStart = Number.isFinite(seeked)
    ? Math.max(start, Math.min(end, seeked))
    : Math.max(0, start - 0.05);
  const playEnd = end + 0.15;
  turnPlayArticle = button?.closest?.("article.speaker-turn") || null;
  if (turnPlayArticle) delete turnPlayArticle.dataset.turnFinished;
  paintTurnSeek(turnPlayArticle, playStart);
  if (button) {
    if (preferLeg) button.dataset.speaker = speaker || "mixed";
    button.classList.add("is-playing", "is-buffering");
    paintTurnPlayButton(button, true);
  }
  turnPlayAudio = audio;
  const playRate = Number(rate);
  audio.playbackRate = Number.isFinite(playRate) && playRate > 0 ? playRate : savedPlaybackRate();
  turnPlayTick = () => {
    if (token !== turnPlayToken) return;
    paintTurnSeek(turnPlayArticle, audio.currentTime);
  };
  audio.addEventListener("timeupdate", turnPlayTick);
  const startPlayback = async () => {
    if (token !== turnPlayToken) return;
    audio.playbackRate = Number.isFinite(playRate) && playRate > 0 ? playRate : savedPlaybackRate();
    // Seek and buffer the sentence before play. Starting on metadata alone
    // lets the clock sit past this sentence, and the end check then stops it.
    await waitForPlaybackReady(audio);
    if (token !== turnPlayToken) return;
    await waitForSeek(audio, playStart);
    if (token !== turnPlayToken) return;
    await waitForPlaybackReady(audio, { untilTime: playEnd });
    if (token !== turnPlayToken) return;
    paintTurnSeek(turnPlayArticle, playStart);
    if (button) {
      button.classList.remove("is-buffering");
      paintTurnPlayButton(button, true);
    }
    const playPromise = audio.play();
    if (playPromise?.catch) {
      playPromise.catch((err) => {
        if (token !== turnPlayToken) return;
        if (err?.name === "AbortError") return;
        stopTurnPlayback();
      });
    }
    audio.addEventListener(
      "error",
      () => {
        if (token !== turnPlayToken) return;
        stopTurnPlayback();
      },
      { once: true }
    );
    if (untilEnd) {
      turnPlayEndedHandler = () => finishTurnPlayback(turnPlayArticle);
      audio.addEventListener("ended", turnPlayEndedHandler);
      return;
    }
    // Stop from the media clock, and only after this sentence has actually started.
    // A stale currentTime from the previous sentence is already past playEnd.
    const stopAtSegmentEnd = () => {
      if (token !== turnPlayToken) return;
      if (audio.seeking) return;
      if (audio.currentTime + 0.08 < playStart) return;
      const reachedEnd = audio.ended || audio.currentTime >= playEnd;
      if (!reachedEnd) return;
      try {
        audio.pause();
      } catch (_) {
        /* ignore */
      }
      finishTurnPlayback(turnPlayArticle);
    };
    turnPlayTimer = setInterval(stopAtSegmentEnd, 40);
    turnPlayEndedHandler = stopAtSegmentEnd;
    audio.addEventListener("ended", turnPlayEndedHandler);
  };
  if (audio.readyState >= 1) startPlayback();
  else audio.addEventListener("loadedmetadata", () => startPlayback(), { once: true });
}

function beginTurnEdit(article) {
  if (!article || !activeCallDetail) return;
  const index = Number(article.dataset.turnIndex);
  const turn = activeCallDetail._turns?.[index];
  if (!turn || article.classList.contains("editing")) return;
  article.classList.add("editing");
  turnReviewRate = 0.75;
  article.innerHTML = `
    <div class="who-row">
      <div class="who">תיקון תור · ${speakerLabel(turn.speaker, activeCallDetail?.speaker_names)}</div>
      <div class="turn-play-group">
        <button type="button" class="turn-play" data-role="play" data-speaker="${escapeHtml(turn.speaker || "mixed")}" aria-label="השמע תור" title="השמע תור">▶</button>
        <button type="button" class="turn-play turn-play-to-end" data-role="play-to-end" data-speaker="${escapeHtml(turn.speaker || "mixed")}" aria-label="השמע עד הסוף" title="השמע עד סוף השיחה">▶|</button>
        <button type="button" class="turn-rate is-on" data-role="rate" data-rate="0.75" aria-pressed="true" title="השמעה איטית לפענוח">0.75×</button>
        <button type="button" class="turn-rate" data-role="rate" data-rate="1" aria-pressed="false" title="השמעה במהירות רגילה">1×</button>
        <span class="turn-play-source" data-role="play-source"></span>
      </div>
    </div>
    ${turnSeekMarkup(turn)}
    ${sentenceMetersMarkup(turn)}
    <div class="turn-edit">
      ${
        Array.isArray(turn.loose) && turn.loose.length
          ? `<div class="turn-loose" dir="auto">${highlightAsrWeak(highlightLoose(turn.text, turn.loose, escapeHtml, { approve: true, fill: true }), turn.asr_weak, escapeHtml, { approve: true, fill: true })}</div>`
          : ""
      }
      <textarea dir="auto">${escapeHtml(turn.text)}</textarea>
      <div class="eleven-clip" data-role="eleven-result" hidden>
        <div class="eleven-clip-label">ElevenLabs</div>
        <p dir="auto" data-role="eleven-text"></p>
        <button type="button" class="ghost-btn" data-role="eleven-use" hidden>השתמש בטקסט</button>
      </div>
      <div class="turn-edit-row">
        <select data-role="speaker">
          <option value="caller" ${turn.speaker === "caller" ? "selected" : ""}>לקוח</option>
          <option value="agent" ${turn.speaker === "agent" ? "selected" : ""}>נציג</option>
          <option value="mixed" ${turn.speaker === "mixed" ? "selected" : ""}>משולב</option>
        </select>
        <label>מ־<input data-role="t0" type="number" step="0.1" value="${Number(turn.t0 || 0).toFixed(1)}" style="width:4.5rem" /></label>
        <label>עד־<input data-role="t1" type="number" step="0.1" value="${Number(turn.t1 || turn.t0 || 0).toFixed(1)}" style="width:4.5rem" /></label>
        <button type="button" class="ghost-btn" data-role="eleven" title="שלח רק את המשפט הזה ל-ElevenLabs">שלח ל-ElevenLabs</button>
        <button type="button" class="primary-btn" data-role="save">שמור תיקון</button>
        <button type="button" class="ghost-btn" data-role="silence" title="המילים לא נאמרו. השורה יורדת, והאימון לומד שהקטע בלי דיבור">אין דיבור</button>
        <button type="button" class="ghost-btn" data-role="cancel">ביטול</button>
      </div>
    </div>`;
  const selectedSpeaker = () =>
    article.querySelector('[data-role="speaker"]')?.value || turn.speaker || "mixed";
  const paintEditPlayback = () => {
    const speaker = selectedSpeaker();
    const label = speakerLabel(speaker, activeCallDetail?.speaker_names);
    const source = article.querySelector('[data-role="play-source"]');
    if (source) source.textContent = `השמעה: ${label}`;
    article.querySelectorAll(".turn-play").forEach((btn) => {
      btn.dataset.speaker = speaker;
      paintTurnPlayButton(btn, btn.classList.contains("is-playing"));
    });
    const playing = Boolean(article.querySelector(".turn-play.is-playing"));
    paintSpeakerFocus(speaker, { preview: true });
    if (!playing) turnPlayPreviewSpeaker = speaker;
  };
  const playFromEdit = (button, untilEnd, { restart = false } = {}) => {
    const t0 = Number(article.querySelector('[data-role="t0"]')?.value || turn.t0 || 0);
    const t1 = Number(article.querySelector('[data-role="t1"]')?.value || turn.t1 || t0);
    playTurnSegment(t0, t1, selectedSpeaker(), button, {
      untilEnd,
      restart,
      preferLeg: true,
      fromTime: turnSeekStart(article, { t0, t1 }),
      rate: turnReviewRate,
    });
    paintEditPlayback();
  };
  paintEditPlayback();
  article.querySelector('[data-role="speaker"]')?.addEventListener("change", () => {
    const playing = article.querySelector(".turn-play.is-playing");
    paintEditPlayback();
    if (!playing) return;
    playFromEdit(playing, playing.dataset.role === "play-to-end", { restart: true });
  });
  article.querySelector('[data-role="play"]')?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    playFromEdit(e.currentTarget, false);
  });
  article.querySelector('[data-role="play-to-end"]')?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    playFromEdit(e.currentTarget, true);
  });
  const paintReviewRate = () => {
    article.querySelectorAll('[data-role="rate"]').forEach((btn) => {
      const on = Math.abs(Number(btn.dataset.rate) - turnReviewRate) < 0.02;
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  };
  article.querySelectorAll('[data-role="rate"]').forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const next = Number(btn.dataset.rate);
      if (!Number.isFinite(next) || next <= 0) return;
      turnReviewRate = next;
      paintReviewRate();
      if (turnPlayAudio) turnPlayAudio.playbackRate = turnReviewRate;
    });
  });
  paintReviewRate();
  const elevenBox = article.querySelector('[data-role="eleven-result"]');
  const elevenText = article.querySelector('[data-role="eleven-text"]');
  const elevenUse = article.querySelector('[data-role="eleven-use"]');
  const showEleven = (text, { usable = false } = {}) => {
    if (!elevenBox || !elevenText) return;
    elevenBox.hidden = false;
    elevenText.textContent = text || "";
    if (elevenUse) elevenUse.hidden = !usable;
  };
  article.querySelector('[data-role="eleven"]')?.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    const btn = e.currentTarget;
    if (!activeCallDetailId || btn.disabled) return;
    const t0 = Number(article.querySelector('[data-role="t0"]')?.value || turn.t0 || 0);
    const t1 = Number(article.querySelector('[data-role="t1"]')?.value || turn.t1 || t0);
    btn.disabled = true;
    const previous = btn.textContent;
    btn.textContent = "שולח…";
    showEleven("שולח את המשפט ל-ElevenLabs…");
    try {
      const res = await apiFetch(
        `/api/calls/${encodeURIComponent(activeCallDetailId)}/sentence-elevenlabs`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            speaker: selectedSpeaker(),
            t0,
            t1,
          }),
        }
      );
      const raw = await res.text();
      if (!res.ok) throw new Error(raw || `HTTP ${res.status}`);
      const payload = JSON.parse(raw);
      const heard = (payload.text || "").trim();
      showEleven(heard || "ElevenLabs לא החזיר טקסט למשפט הזה.", { usable: Boolean(heard) });
      if (callDetailRetranscribeStatus) {
        callDetailRetranscribeStatus.textContent = heard
          ? "ElevenLabs החזיר תמלול למשפט. אפשר להשוות ולשמוע שוב ב־0.75×."
          : "ElevenLabs לא החזיר טקסט למשפט הזה.";
      }
    } catch (err) {
      let message = err?.message || "שליחה ל-ElevenLabs נכשלה.";
      try {
        const parsed = JSON.parse(message);
        message = parsed.detail || message;
      } catch (_) {
        /* plain text */
      }
      showEleven(String(message).slice(0, 220));
      if (callDetailRetranscribeStatus) {
        callDetailRetranscribeStatus.textContent = String(message).slice(0, 180);
      }
    } finally {
      btn.disabled = false;
      btn.textContent = previous;
    }
  });
  article.querySelector('[data-role="eleven-use"]')?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const heard = (elevenText?.textContent || "").trim();
    const field = article.querySelector("textarea");
    if (!heard || !field || elevenUse?.hidden) return;
    field.value = heard;
    field.dispatchEvent(new Event("input", { bubbles: true }));
    field.focus();
  });
  article.querySelector('[data-role="cancel"]')?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    stopTurnPlayback();
    renderCallDetail(activeCallDetail, activeCallDetailId);
  });
  const draftField = article.querySelector("textarea");
  const refreshDraftScores = () => {
    if (!activeCallDetailId || !draftField) return;
    const token = ++draftScoreToken;
    const payload = {
      text: draftField.value || "",
      speaker: selectedSpeaker(),
      t0: Number(article.querySelector('[data-role="t0"]')?.value || turn.t0 || 0),
      t1: Number(article.querySelector('[data-role="t1"]')?.value || turn.t1 || turn.t0 || 0),
    };
    apiFetch(`/api/calls/${encodeURIComponent(activeCallDetailId)}/sentence-scores`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then(async (res) => {
        if (!res.ok) throw new Error(await res.text());
        return res.json();
      })
      .then((scores) => {
        if (token !== draftScoreToken || !article.classList.contains("editing")) return;
        const next = {
          ...turn,
          consistency: scores.consistency,
          asr_confidence: scores.asr_manual ? turn.asr_confidence : scores.asr_confidence,
          asr_confidence_mean: scores.asr_manual ? turn.asr_confidence_mean : scores.asr_confidence_mean,
          asr_manual: Boolean(scores.asr_manual),
        };
        paintTurnMeters(article, next);
      })
      .catch(() => {});
  };
  draftField?.addEventListener("input", () => {
    clearTimeout(draftScoreTimer);
    draftScoreTimer = setTimeout(refreshDraftScores, 380);
  });
  refreshDraftScores();
  const saveTurn = async (silence) => {
    const edited = silence ? "" : article.querySelector("textarea")?.value || "";
    const speaker = article.querySelector('[data-role="speaker"]')?.value || turn.speaker;
    const editedT0 = Number(article.querySelector('[data-role="t0"]')?.value || turn.t0 || 0);
    const editedT1 = Number(article.querySelector('[data-role="t1"]')?.value || turn.t1 || editedT0);
    const windowed = correctionWindow(turn, edited, silence);
    const text = windowed.text;
    const t0 = turn.parentKey ? windowed.t0 : silence ? Number(turn.t0 || 0) : editedT0;
    const t1 = turn.parentKey
      ? windowed.t1
      : silence
        ? Number(turn.t1 || turn.t0 || 0)
        : editedT1;
    const drop = windowed.silence;
    const btn = article.querySelector(silence ? '[data-role="silence"]' : '[data-role="save"]');
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch(
        `/api/calls/${encodeURIComponent(activeCallDetailId)}/corrections`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            speaker,
            t0,
            t1,
            silence: drop,
            from_speaker: turn.speaker,
          }),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const result = await res.json();
      renderCallDetail(
        {
          ...activeCallDetail,
          text: result.text,
          final_text: result.text,
          transcript: result.text,
          segments: result.segments || [],
          speakers: result.speakers || [],
          audio: result.audio || activeCallDetail.audio || {},
          status: "ended",
        },
        activeCallDetailId
      );
      if (callDetailRetranscribeStatus) {
        callDetailRetranscribeStatus.textContent = silence
          ? "השורה ירדה. האימון הבא ילמד שהקטע בלי מילים."
          : "התיקון נשמר לקליפ זהב ולמילון.";
      }
    } catch (err) {
      if (btn) btn.disabled = false;
      if (callDetailRetranscribeStatus) {
        callDetailRetranscribeStatus.textContent = silence
          ? "מחיקת השורה נכשלה."
          : "שמירת התיקון נכשלה.";
      }
    }
  };
  article.querySelector('[data-role="save"]')?.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    await saveTurn(false);
  });
  article.querySelector('[data-role="silence"]')?.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    await saveTurn(true);
  });
}

const callScoresStatus = document.getElementById("callScoresStatus");
let callDetailToken = 0;
let callDetailLoading = false;

function callDetailActionButtons() {
  return [...(callDetailDialog?.querySelectorAll('.call-dialog-actions button:not([value="cancel"])') || [])];
}

function setCallScoresStatus(text) {
  if (!callScoresStatus) return;
  callScoresStatus.textContent = text;
  callScoresStatus.hidden = !text;
}

// A late action from an earlier call may re-enable a button while this one loads.
callDetailDialog?.addEventListener(
  "click",
  (event) => {
    if (!callDetailLoading) return;
    if (!event.target.closest?.('.call-dialog-actions button:not([value="cancel"])')) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  },
  true
);

function callDetailInUse(idleDisabled) {
  if (callDetailSpeakers.querySelector(".speaker-turn.editing, .turn-play.is-playing, .turn-play.is-buffering")) {
    return true;
  }
  return callDetailActionButtons().some((button) => button.disabled && !idleDisabled.has(button));
}

async function followCallScores(callId, token) {
  const current = () => token === callDetailToken && callDetailDialog.open;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const idleDisabled = new Set(callDetailActionButtons().filter((button) => button.disabled));
  idleDisabled.delete(trainEvalBtn);
  idleDisabled.delete(goldStandardBtn);
  setCallScoresStatus("מחשב ציוני משפטים ברקע. אפשר להשתמש בשיחה בינתיים.");
  try {
    let data = { pending: true };
    let delay = 4000;
    while (true) {
      await wait(delay);
      if (!current()) return;
      const before = activeCallDetail;
      const res = await apiFetch(`/api/admin/calls/${encodeURIComponent(callId)}/scores`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
      if (!current()) return;
      if (data.pending) continue;
      if (callDetailInUse(idleDisabled)) {
        setCallScoresStatus("ציוני המשפטים מוכנים ויוצגו כשתסיים את הפעולה הנוכחית.");
        while (callDetailInUse(idleDisabled)) {
          await wait(1000);
          if (!current()) return;
        }
      } else if (before === activeCallDetail) {
        break;
      }
      // The transcript may have changed meanwhile, so read it again.
      delay = 0;
    }
    setCallScoresStatus("");
    if (!activeCallDetail || !Array.isArray(data.segments) || !data.segments.length) return;
    const { pending, ...scores } = data;
    const scroll = callDetailSpeakers.scrollTop;
    renderCallDetail(
      { ...activeCallDetail, ...scores, scores_pending: false },
      callId,
      { reloadContact: false, keepAudio: true }
    );
    callDetailSpeakers.scrollTop = scroll;
  } catch (_) {
    if (current()) setCallScoresStatus("");
  }
}

callDetailDialog?.addEventListener("close", () => {
  callDetailToken += 1;
  stopTurnPlayback();
  stopKaraokeSync();
});

async function openCallDetail(callId) {
  if (!callDetailDialog || !callId) return;
  const token = ++callDetailToken;
  stopTurnPlayback();
  stopKaraokeSync();
  activeCallDetailId = callId;
  activeCallDetail = null;
  callDetailLoading = true;
  for (const button of callDetailActionButtons()) button.disabled = true;
  for (const button of [trainEvalBtn, goldStandardBtn]) button?.setAttribute("aria-pressed", "false");
  if (goldStandardBtn) {
    goldStandardBtn.dataset.blocked = "";
    goldStandardBtn.removeAttribute("aria-disabled");
  }
  setCallScoresStatus("");
  contactSuggestToken += 1;
  hideContactSuggestion();
  renderShareLink({});
  for (const box of [callDetailSummary, callDetailTika]) {
    if (box) {
      box.hidden = true;
      box.innerHTML = "";
    }
  }
  callDetailTitle.textContent = "טוען שיחה…";
  callDetailMeta.textContent = "";
  if (callDetailRetranscribeStatus) callDetailRetranscribeStatus.textContent = "";
  activeDeltas = [];
  if (callDetailDeltas) {
    callDetailDeltas.hidden = true;
    callDetailDeltas.innerHTML = "";
  }
  callDetailAudio.innerHTML = "";
  callDetailSpeakers.innerHTML = `<p class="live-empty">טוען תמליל מלא…</p>`;
  callDetailRaw.textContent = "";
  paintSpeakerFocus();
  callDetailDialog.showModal();
  try {
    let call = null;
    const liveRes = await apiFetch(`/api/calls/live/${encodeURIComponent(callId)}`);
    if (liveRes.ok) call = await liveRes.json();
    // An ended call stays in memory with the single live channel. The saved
    // catalog is the copy that has both speakers.
    if (!call || !call.status || call.status === "ended" || call.status === "error") {
      const storedRes = await apiFetch(
        `/api/admin/calls/${encodeURIComponent(callId)}`
      );
      if (storedRes.ok) {
        const stored = await storedRes.json();
        const storedSegments = Array.isArray(stored.segments) ? stored.segments : [];
        call = {
          ...(call || {}),
          ...stored,
          segments: storedSegments.length
            ? storedSegments
            : (call && call.segments) || [],
          audio:
            stored.audio && Object.keys(stored.audio).length
              ? stored.audio
              : (call && call.audio) || {},
          text: stored.text || stored.transcript || (call && call.text) || "",
          final_text:
            stored.final_text || stored.text || (call && call.final_text) || "",
          speakers:
            Array.isArray(stored.speakers) && stored.speakers.length
              ? stored.speakers
              : (call && call.speakers) || [],
          status: "ended",
        };
      }
    }
    if (token !== callDetailToken) return;
    if (!call) throw new Error("missing");
    callDetailLoading = false;
    for (const button of [speakerFocusBtn, compareElevenBtn, weakSentencesBtn]) {
      if (button) button.disabled = false;
    }
    renderCallDetail(call, callId);
    if (call.scores_pending) followCallScores(callId, token);
  } catch (err) {
    if (token !== callDetailToken) return;
    callDetailLoading = true;
    for (const button of callDetailActionButtons()) button.disabled = true;
    callDetailTitle.textContent = "השיחה לא נטענה";
    callDetailSpeakers.innerHTML = `<p class="live-empty">לא ניתן לפתוח את השיחה.</p>`;
  }
}

function applyLooseText(text, from, to) {
  const needle = String(from || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  if (!needle) return text;
  const re = new RegExp(`(?<![\\u0590-\\u05FF])${needle}(?![\\u0590-\\u05FF])`);
  return String(text || "").replace(re, to);
}

async function postLooseDecision(button, payload, okMessage, failMessage) {
  const article = button.closest("article.speaker-turn");
  if (!article || !activeCallDetailId) return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  if (!turn) return;
  button.disabled = true;
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/corrections`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          speaker: turn.speaker,
          ...payload,
          ...(() => {
            const windowed = correctionWindow(
              turn,
              payload.text == null ? turn.text : payload.text,
              false
            );
            return {
              t0: windowed.t0,
              t1: windowed.t1,
              text: payload.text == null ? payload.text : windowed.text,
            };
          })(),
        }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const result = await res.json();
    renderCallDetail(
      {
        ...activeCallDetail,
        text: result.text,
        final_text: result.text,
        transcript: result.text,
        segments: result.segments || [],
        speakers: result.speakers || [],
        audio: result.audio || activeCallDetail.audio || {},
        status: "ended",
      },
      activeCallDetailId
    );
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = okMessage;
    }
  } catch (_) {
    button.disabled = false;
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = failMessage;
    }
  }
}

async function approveLooseSuggestion(button) {
  const article = button.closest("article.speaker-turn");
  if (!article || !activeCallDetailId) return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  if (!turn) return;
  const from = button.dataset.from || "";
  const to = button.dataset.to || "";
  const text = applyLooseText(turn.text, from, to);
  if (!to || text === turn.text) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "ההצעה לא נמצאה בטקסט.";
    }
    return;
  }
  await postLooseDecision(
    button,
    { text },
    "ההצעה אושרה ונשמרה לתיקון.",
    "אישור ההצעה נכשל."
  );
}

async function keepLooseDetected(button) {
  const article = button.closest("article.speaker-turn");
  if (!article || !activeCallDetailId) return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  if (!turn) return;
  const term = String(button.dataset.term || "").trim();
  if (!term) return;
  await postLooseDecision(
    button,
    { text: turn.text, confirm_terms: [term] },
    `נשמרה המילה שזוהתה: ${term}`,
    "שמירת המילה שזוהתה נכשלה."
  );
}

function seekTurnFromEvent(event) {
  const seek = event.target?.closest?.("[data-role='turn-seek']");
  if (!seek) return;
  event.stopPropagation();
  const article = seek.closest("article.speaker-turn");
  if (!article) return;
  const turn = activeCallDetail?._turns?.[Number(article.dataset.turnIndex)];
  const time = seekTimeFromControl(article, seek, turn);
  delete article.dataset.turnFinished;
  paintTurnSeek(article, time);
  const playing = article.querySelector(".turn-play.is-playing");
  if (playing) {
    const bounds = turnBounds(article, turn);
    const speaker =
      article.querySelector('[data-role="speaker"]')?.value || turn?.speaker || "mixed";
    playTurnSegment(bounds.t0, bounds.t1, speaker, playing, {
      untilEnd: playing.dataset.role === "play-to-end",
      restart: true,
      preferLeg: article.classList.contains("editing"),
      fromTime: time,
    });
    return;
  }
  const resolved = resolveTurnAudio(turn?.speaker || "mixed");
  if (resolved.audio) {
    try {
      resolved.audio.currentTime = time;
    } catch (_) {
      /* seek before metadata */
    }
  }
}

callDetailSpeakers?.addEventListener("pointerdown", (event) => {
  const seek = event.target?.closest?.("[data-role='turn-seek']");
  if (!seek) return;
  seek.dataset.scrubbing = "1";
  event.stopPropagation();
});
callDetailSpeakers?.addEventListener("input", (event) => {
  seekTurnFromEvent(event);
});
callDetailSpeakers?.addEventListener("change", (event) => {
  const seek = event.target?.closest?.("[data-role='turn-seek']");
  if (seek) delete seek.dataset.scrubbing;
  seekTurnFromEvent(event);
});

callDetailSpeakers?.addEventListener("click", (e) => {
  const keepBtn = e.target.closest?.('[data-role="keep"]');
  if (keepBtn) {
    e.preventDefault();
    e.stopPropagation();
    if (!isAdmin()) return;
    keepLooseDetected(keepBtn);
    return;
  }
  const suggestBtn = e.target.closest?.('[data-role="suggest"]');
  if (suggestBtn) {
    e.preventDefault();
    e.stopPropagation();
    if (!isAdmin()) return;
    const article = suggestBtn.closest("article.speaker-turn");
    const field = article?.querySelector("textarea");
    const from = suggestBtn.dataset.from || "";
    const to = suggestBtn.dataset.to || "";
    if (field && to) {
      const next = applyLooseText(field.value, from, to);
      if (next !== field.value) field.value = next;
    }
    return;
  }
  const approveBtn = e.target.closest?.('[data-role="approve"]');
  if (approveBtn) {
    e.preventDefault();
    e.stopPropagation();
    if (!isAdmin()) return;
    approveLooseSuggestion(approveBtn);
    return;
  }
  const swapBtn = e.target.closest?.('[data-role="swap-speaker"]');
  if (swapBtn) {
    e.preventDefault();
    e.stopPropagation();
    if (!isAdmin()) return;
    swapTurnSpeaker(swapBtn.closest("article.speaker-turn"));
    return;
  }
  const meterBtn = e.target.closest?.('[data-role="sentence-meter"]');
  if (meterBtn) {
    e.preventDefault();
    e.stopPropagation();
    const article = meterBtn.closest("article.speaker-turn");
    if (!article) return;
    callDetailSpeakers.querySelectorAll(".is-meter-focus").forEach((node) => node.classList.remove("is-meter-focus"));
    article.classList.add("is-meter-focus");
    article.scrollIntoView({ block: "nearest", behavior: "smooth" });
    article.focus?.();
    return;
  }
  const playBtn = e.target.closest?.('[data-role="play"], [data-role="play-to-end"]');
  if (playBtn) {
    e.preventDefault();
    e.stopPropagation();
    const article = playBtn.closest("article.speaker-turn");
    if (!article || article.classList.contains("editing")) return;
    const index = Number(article.dataset.turnIndex);
    const turn = activeCallDetail?._turns?.[index];
    if (!turn) return;
    playTurnSegment(turn.t0, turn.t1, turn.speaker, playBtn, {
      untilEnd: playBtn.dataset.role === "play-to-end",
      fromTime: turnSeekStart(article, turn),
    });
    return;
  }
  const article = e.target.closest?.("article.speaker-turn");
  if (!article || article.classList.contains("editing")) return;
  if (e.target.closest?.("button, textarea, select, input, a, .turn-seek")) return;
  if (!isAdmin()) return;
  beginTurnEdit(article);
});

function renderRetranscribeProgress(percent, message) {
  if (!callDetailRetranscribeStatus) return;
  const pct = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  callDetailRetranscribeStatus.innerHTML = `
    <span class="retranscribe-progress" role="status">
      <span class="retranscribe-spinner" aria-hidden="true"></span>
      <span class="retranscribe-copy">${escapeHtml(message || "מתמלל מחדש…")}</span>
      <strong class="retranscribe-pct">${pct}%</strong>
    </span>
    <span class="retranscribe-bar" aria-hidden="true"><span style="width:${pct}%"></span></span>`;
}

async function retranscribeActiveCall() {
  if (!activeCallDetailId || !retranscribeBtn) return;
  retranscribeBtn.disabled = true;
  if (compareElevenBtn) compareElevenBtn.disabled = true;
  renderRetranscribeProgress(1, "מתחיל תמלול מחדש…");
  let stopPoll = false;
  const poll = (async () => {
    while (!stopPoll) {
      try {
        const progRes = await apiFetch(
          `/api/calls/${encodeURIComponent(activeCallDetailId)}/retranscribe/progress`
        );
        if (stopPoll) break;
        if (progRes.ok) {
          const prog = await progRes.json();
          if (stopPoll) break;
          // The POST handler owns the finished/error line. A late poll of
          // status=done used to paint the spinner back on at 100%.
          if (prog?.status === "running") {
            renderRetranscribeProgress(
              prog.percent ?? 0,
              prog.message || "מתמלל מחדש…"
            );
          }
        }
      } catch (_) {
        /* keep waiting on the main request */
      }
      await new Promise((resolve) => setTimeout(resolve, 450));
    }
  })();
  let doneMessage = "";
  try {
    const res = await apiFetch(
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
        speakers: result.speakers || ["mixed"],
        status: "ended",
        ...(result.manifest || {}),
      },
      activeCallDetailId
    );
    const ms = result.processing_ms != null ? ` · ${Math.round(result.processing_ms)}ms` : "";
    doneMessage = `תמלול מחדש הושלם${ms}`;
  } catch (err) {
    doneMessage = apiDetailText(err?.message, "תמלול מחדש נכשל — נסה שוב.");
  } finally {
    stopPoll = true;
    await poll;
    if (callDetailRetranscribeStatus && doneMessage) {
      callDetailRetranscribeStatus.textContent = doneMessage;
    }
    retranscribeBtn.disabled = false;
    if (compareElevenBtn) compareElevenBtn.disabled = false;
  }
}

async function markActiveCallContext() {
  if (!activeCallDetailId || !contextMarksBtn) return;
  contextMarksBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "בודק קונטקסט של כל השיחה…";
  }
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/context-marks`,
      { method: "POST" }
    );
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || `HTTP ${res.status}`);
    }
    const result = await res.json();
    const segments = result.segments || [];
    renderCallDetail(
      {
        ...(activeCallDetail || {}),
        call_id: result.call_id || activeCallDetailId,
        segments,
      },
      activeCallDetailId
    );
    if (callDetailRetranscribeStatus) {
      const count = Number(result.loose_count) || 0;
      callDetailRetranscribeStatus.textContent = count
        ? `סומנו ${count} מילים עם התאמה חלשה. ההצעה מופיעה ליד הסימון, והטקסט לא השתנה.`
        : "אין מילים עם התאמה חלשה. הטקסט לא השתנה.";
    }
  } catch (_) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "בדיקת הקונטקסט נכשלה — נסה שוב.";
    }
    if (contextMarksBtn) contextMarksBtn.disabled = false;
  }
}

function customerLabel(call) {
  const name = String((call && call.customer_name) || "").trim();
  const company = String((call && call.customer_company) || "").trim();
  if (name && company && company !== name) return `${name} · ${company}`;
  return name;
}

function usablePartyName(value) {
  const name = String(value || "").trim();
  if (!name || looksLikeAsrGarbageName(name)) return "";
  return name;
}

function callCustomerName(call) {
  return usablePartyName(call && call.customer_company);
}

function callContactName(call) {
  const contact = usablePartyName(call && call.customer_name);
  const customer = callCustomerName(call);
  if (!contact || contact === customer) return "";
  return contact;
}

function callSortCustomerName(call) {
  return (
    callCustomerName(call) ||
    callContactName(call) ||
    usablePartyName(call && call.customer_name) ||
    externalPhone(call) ||
    "לקוח לא מזוהה"
  );
}

function callIdentityHtml(call) {
  const customer = callCustomerName(call);
  const contact = callContactName(call);
  const phone = externalPhone(call);
  const heading = customer || contact || partyLabel(call);
  const showContact = Boolean(customer && contact);
  const showPhone = Boolean(phone && heading !== phone);
  return `
      <div class="call-card-identity">
        <strong class="call-card-customer">${escapeHtml(heading)}</strong>
        ${showContact ? `<span class="call-card-contact">איש קשר: ${escapeHtml(contact)}</span>` : ""}
        ${showPhone ? `<span class="call-card-phone">${escapeHtml(phone)}</span>` : ""}
      </div>`;
}

function callsSortMode() {
  const select = document.getElementById("callsSort");
  const value = String((select && select.value) || "time");
  return value === "customer" ? "customer" : "time";
}

function compareHebrew(a, b) {
  return String(a || "").localeCompare(String(b || ""), "he", { sensitivity: "base" });
}

function extensionFromChannel(channel) {
  const raw = String(channel || "");
  const m = raw.match(/^(?:SIP|PJSIP|IAX2|Local)\/(\d{2,5})(?:-|;|@|$)/i);
  return m ? m[1] : "";
}

function extensionLabel(call) {
  const ext = String(
    (call && call.extension) ||
      (call && call.local_extension) ||
      extensionFromChannel(call && call.channel) ||
      ""
  ).trim();
  const alias = String((call && call.extension_alias) || "").trim();
  if (!ext) return alias;
  return alias ? `שלוחה ${ext} · ${alias}` : `שלוחה ${ext}`;
}

function remotePartyLabel(call) {
  const source = String((call && call.source_phone) || "").trim();
  const remoteAlias = String((call && call.remote_alias) || "").trim();
  const ext = String((call && call.extension) || "").trim();
  if (!source) return remoteAlias;
  if (/^\d{2,5}$/.test(source) && source !== ext) {
    return remoteAlias
      ? `פנימי · שלוחה ${source} · ${remoteAlias}`
      : `פנימי · שלוחה ${source}`;
  }
  if (remoteAlias) return remoteAlias;
  return source;
}

function partyLabel(call) {
  const phone = externalPhone(call);
  if (isIdentifiedCustomer(call)) {
    const customer = customerLabel(call);
    return phone ? `${customer} · ${phone}` : customer;
  }
  if (phone) return phone;
  const remote = remotePartyLabel(call);
  if (remote) return remote;
  // Live WebSocket payloads use caller / connected_line before CRM save.
  for (const key of ["connected_line", "caller"]) {
    const raw = String((call && call[key]) || "").trim();
    if (raw && !/^\d{2,5}$/.test(raw)) return raw;
    if (/^\d{2,5}$/.test(raw)) return `שלוחה ${raw}`;
  }
  const alias = String((call && call.extension_alias) || "").trim();
  return alias || "לקוח לא מזוהה";
}

function tikaStatusLabel(status) {
  const raw = String(status || "").trim().toLowerCase();
  if (!raw) return "";
  if (["close", "closed", "סגורה", "סגור"].includes(raw)) return "סגורה";
  if (["in_progress", "in-progress", "progress", "בטיפול"].includes(raw))
    return "בטיפול";
  if (["open", "פתוחה", "פתוח"].includes(raw)) return "פתוחה";
  return String(status || "").trim();
}

function tikaTicketIsClosed(ticket) {
  const raw = String(ticket?.status || "").trim().toLowerCase();
  return ["close", "closed", "סגורה", "סגור"].includes(raw);
}

function tikaCollectTickets(tika) {
  const buckets = [
    tika?.open_tickets,
    tika?.candidates,
    tika?.tickets,
    tika?.closed_tickets,
    tika?.recent_tickets,
  ];
  const byId = new Map();
  for (const group of buckets) {
    if (!Array.isArray(group)) continue;
    for (const ticket of group) {
      if (!ticket || typeof ticket !== "object") continue;
      const id = ticket.id != null ? String(ticket.id) : "";
      if (!id) continue;
      const prev = byId.get(id);
      if (!prev) {
        byId.set(id, { ...ticket });
        continue;
      }
      // Prefer richer issue/status when merging duplicate ids.
      byId.set(id, {
        ...prev,
        ...ticket,
        issue: ticket.issue || prev.issue,
        status: ticket.status || prev.status,
      });
    }
  }
  return [...byId.values()];
}

function tikaTicketBadge(c) {
  const tika = c?.tika && typeof c.tika === "object" ? c.tika : null;
  if (!tika) return "";
  const all = tikaCollectTickets(tika);
  const linked = Array.isArray(tika.open_tickets) ? tika.open_tickets : [];
  if (tika.linked && linked.length) {
    const first = linked[0];
    const label = first?.id != null ? `#${first.id}` : "קריאה";
    const st = tikaStatusLabel(first?.status);
    return `<span class="badge pos" title="${escapeHtml(first?.issue || "")}">Tika ${escapeHtml(String(label))}${st ? ` · ${escapeHtml(st)}` : ""}</span>`;
  }
  const closed = all.filter(tikaTicketIsClosed);
  if (closed.length) {
    const first = closed[0];
    const label = first?.id != null ? `#${first.id}` : "קריאה";
    return `<span class="badge neu" title="${escapeHtml(first?.issue || "")}">Tika ${escapeHtml(String(label))} · סגורה</span>`;
  }
  const openish = all.filter((t) => !tikaTicketIsClosed(t));
  if (openish.length) {
    return `<span class="badge neu">Tika ${openish.length} מועמדות</span>`;
  }
  if (tika.id != null) {
    return `<span class="badge neu">Tika נשמר</span>`;
  }
  return "";
}

function renderCallTika(call) {
  if (!callDetailTika) return;
  const tika = call?.tika && typeof call.tika === "object" ? call.tika : null;
  const reminder =
    tika?.reminder && typeof tika.reminder === "object" ? tika.reminder : null;
  const allTickets = tikaCollectTickets(tika);
  if (
    !tika ||
    (tika.id == null &&
      !tika.linked &&
      !allTickets.length &&
      !reminder)
  ) {
    callDetailTika.hidden = true;
    callDetailTika.innerHTML = "";
    return;
  }
  const linked = Array.isArray(tika.open_tickets) ? tika.open_tickets : [];
  const linkedIds = new Set(linked.map((t) => String(t?.id ?? "")));
  const openish = allTickets.filter((t) => !tikaTicketIsClosed(t));
  const closed = allTickets.filter(tikaTicketIsClosed);
  const candidates = openish.filter((t) => !linkedIds.has(String(t.id)));
  const who = [tika.customer_name, tika.first_name, tika.last_name]
    .map((part) => String(part || "").trim())
    .filter(Boolean);
  const person = who.length
    ? escapeHtml(who.join(" · "))
    : "";
  const ticketList = (items, title) => {
    if (!items.length) return "";
    return `
      <div class="tika-block">
        <strong>${title}</strong>
        <ul>
          ${items
            .map((t) => {
              const issue = escapeHtml(String(t.issue || ""));
              const id = t.id != null ? `#${escapeHtml(String(t.id))}` : "";
              const status = tikaStatusLabel(t.status);
              const statusBit = status
                ? ` · ${escapeHtml(status)}`
                : "";
              return `<li><span dir="ltr">${id}</span>${statusBit}${issue ? ` — ${issue}` : ""}</li>`;
            })
            .join("")}
        </ul>
      </div>`;
  };
  const listen =
    typeof tika.recording_url === "string" &&
    /^https?:\/\//i.test(tika.recording_url)
      ? `<a class="tika-listen" href="${escapeHtml(tika.recording_url)}" target="_blank" rel="noopener">האזנה לשיחה</a>`
      : "";
  const reminderBlock = reminder
    ? `<div class="tika-block">
        <strong>תזכורת Tika${
          reminder.status ? ` · ${escapeHtml(String(reminder.status))}` : ""
        }</strong>
        <ul>
          <li>${escapeHtml(String(reminder.message || ""))}</li>
          <li>התראה: ${escapeHtml(
            String(reminder.remind_at_display || reminder.remind_at || "")
          )}${
            reminder.event_at_display || reminder.event_at
              ? ` · אירוע: ${escapeHtml(
                  String(reminder.event_at_display || reminder.event_at || "")
                )}`
              : ""
          }${
            reminder.ticket_id != null
              ? ` · #${escapeHtml(String(reminder.ticket_id))}`
              : ""
          }</li>
        </ul>
      </div>`
    : "";
  const linkNote = tika.linked
    ? "מקושר לקריאה"
    : closed.length && !linked.length
      ? "נשמר · יש קריאות סגורות"
      : "נשמר ללא קישור";
  callDetailTika.hidden = false;
  callDetailTika.innerHTML = `
    <div class="tika-head">
      <strong>Tika CRM</strong>
      <span>${linkNote}</span>
      ${person ? `<span>${person}</span>` : ""}
      ${listen}
    </div>
    ${ticketList(linked, "קריאות מקושרות")}
    ${ticketList(
      !linked.length ? openish : candidates,
      !linked.length ? "קריאות פתוחות / בטיפול (מועמדות)" : "מועמדות נוספות"
    )}
    ${ticketList(closed, "קריאות סגורות")}
    ${reminderBlock}
  `;
}
function callDayKey(value) {
  if (value == null || value === "") return "";
  const dt = new Date(String(value).trim());
  if (Number.isNaN(dt.getTime())) return "";
  try {
    const parts = new Intl.DateTimeFormat("en-CA", {
      timeZone: currentTimezone(),
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(dt);
    const y = parts.find((p) => p.type === "year")?.value;
    const m = parts.find((p) => p.type === "month")?.value;
    const d = parts.find((p) => p.type === "day")?.value;
    return y && m && d ? `${y}-${m}-${d}` : "";
  } catch (_) {
    return dt.toISOString().slice(0, 10);
  }
}

function todayDayKey() {
  return callDayKey(new Date().toISOString());
}

function formatDayHeading(dayKey) {
  if (!dayKey) return "ללא תאריך";
  const today = todayDayKey();
  if (dayKey === today) return "היום";
  const yesterday = callDayKey(new Date(Date.now() - 86400000).toISOString());
  if (dayKey === yesterday) return "אתמול";
  const [y, m, d] = dayKey.split("-");
  if (y && m && d) return `${d}.${m}.${y}`;
  return dayKey;
}

function loadDayOpenState() {
  try {
    return JSON.parse(sessionStorage.getItem("hlb-call-days") || "{}") || {};
  } catch (_) {
    return {};
  }
}

function saveDayOpenState(map) {
  try {
    sessionStorage.setItem("hlb-call-days", JSON.stringify(map));
  } catch (_) {
    /* ignore quota */
  }
}

function isDayGroupOpen(dayKey, saved) {
  if (Object.prototype.hasOwnProperty.call(saved, dayKey)) {
    return Boolean(saved[dayKey]);
  }
  return dayKey === todayDayKey();
}

function callScoreBadges(call) {
  const consistency = scoreNumber(call?.consistency);
  const asr = scoreNumber(call?.asr_confidence);
  const badge = (label, score) => {
    const pct = score == null ? "—" : `${Math.round(score * 100)}%`;
    const level = meterLevel(score);
    return `<span class="badge call-score is-${level}" title="${escapeHtml(`${label} ${pct}`)}">${escapeHtml(label)} ${pct}</span>`;
  };
  return `${badge("קונסיסטנטיות", consistency)}${badge("ודאות ASR", asr)}`;
}

function callListPreview(c) {
  const summary = String(c.summary || "").trim();
  const isAuto =
    summary.startsWith("סיכום אוטומטי") ||
    summary.toLowerCase().startsWith("auto summary:");
  const tikaBadge = tikaTicketBadge(c);
  if (summary && !isAuto) {
    const lines = summary
      .split(/\n/)
      .map((line) => line.trim())
      .filter(Boolean);
    const title = lines[0] || c.subject || "ללא נושא";
    const body = lines.slice(1).join(" · ");
    return {
      title,
      badge: `<span class="badge neu">סיכום</span>${tikaBadge}`,
      body: body
        ? `<p class="call-summary-preview call-preview-clamp">${escapeHtml(body)}</p>`
        : "",
    };
  }
  // List view: subject/summary only — full transcript opens in the detail dialog.
  return {
    title: c.subject || "ללא נושא",
    badge: tikaBadge,
    body: `<p class="call-preview-clamp muted-preview">אין סיכום עדיין · לחץ לפרטים מלאים</p>`,
  };
}

function renderCallCard(c) {
  const id = c.call_id || c.id || "";
  const preview = callListPreview(c);
  const timeOnly = (() => {
    const full = formatDateTime(c.started_at);
    const parts = full.split(", ");
    return parts.length > 1 ? parts[parts.length - 1] : full;
  })();
  return `
    <article class="card call-card" data-call-id="${escapeHtml(id)}" tabindex="0" role="button">
      ${callIdentityHtml(c)}
      <div class="card-meta">
        <span>${escapeHtml(timeOnly)}</span>
        <span>${escapeHtml(extensionLabel(c))}</span>
        <span class="badge ${vibeBadge(c.vibe_label)}">${escapeHtml(c.vibe_label || "ניטרלי")}</span>
        ${preview.badge}
        ${callScoreBadges(c)}
      </div>
      <h3>${escapeHtml(preview.title)}</h3>
      ${preview.body}
      <p class="open-hint">לחץ לפתיחת הקלטה + תמליל מלא</p>
    </article>`;
}

function renderCalls(items) {
  if (!callsResults) return;
  if (!items?.length) {
    callsResults.innerHTML = `<p class="card">לא נמצאו שיחות.</p>`;
    return;
  }
  const sortMode = callsSortMode();
  const groups = new Map();
  for (const c of items) {
    const key =
      sortMode === "customer"
        ? callSortCustomerName(c)
        : callDayKey(c.started_at) || "unknown";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  }
  const saved = loadDayOpenState();
  const ordered = [...groups.entries()].sort((a, b) =>
    sortMode === "customer" ? compareHebrew(a[0], b[0]) : b[0].localeCompare(a[0])
  );
  callsResults.innerHTML = ordered
    .map(([groupKey, calls]) => {
      const byCustomer = sortMode === "customer";
      const open = byCustomer ? true : isDayGroupOpen(groupKey, saved);
      const label = byCustomer ? groupKey : formatDayHeading(groupKey);
      const sortedCalls = byCustomer
        ? [...calls].sort((a, b) =>
            String(b.started_at || "").localeCompare(String(a.started_at || ""))
          )
        : calls;
      return `
    <section class="calls-day-group${open ? "" : " is-collapsed"}" data-day-key="${escapeHtml(groupKey)}" data-group-kind="${byCustomer ? "customer" : "day"}">
      <button type="button" class="calls-day-toggle" data-day-toggle aria-expanded="${open ? "true" : "false"}">
        <span class="day-label">
          <span>${escapeHtml(label)}</span>
          <span class="day-count">${sortedCalls.length} שיחות</span>
        </span>
        <span class="day-chevron" aria-hidden="true">${open ? "▾" : "▸"}</span>
      </button>
      <div class="calls-day-list" ${open ? "" : "hidden"}>
        ${sortedCalls.map(renderCallCard).join("")}
      </div>
    </section>`;
    })
    .join("");
}

function toggleCallsDayGroup(btn) {
  const group = btn.closest(".calls-day-group");
  if (!group) return;
  const dayKey = group.dataset.dayKey || "";
  const willOpen = group.classList.contains("is-collapsed");
  group.classList.toggle("is-collapsed", !willOpen);
  btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
  const chevron = btn.querySelector(".day-chevron");
  if (chevron) chevron.textContent = willOpen ? "▾" : "▸";
  const list = group.querySelector(".calls-day-list");
  if (list) list.hidden = !willOpen;
  if (group.dataset.groupKind !== "customer") {
    const saved = loadDayOpenState();
    saved[dayKey] = willOpen;
    saveDayOpenState(saved);
  }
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
      <p>${escapeHtml([c.company, c.email, c.notes].filter(Boolean).join(" · "))}</p>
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
  const params = new URLSearchParams(new FormData(form || document.getElementById("callsSearch")));
  params.delete("sort");
  const res = await apiFetch(`/api/admin/calls?${params.toString()}`);
  const data = await res.json();
  renderCalls(data.items || []);
  // Keep any still-live PBX calls visible above the CRM list.
  for (const call of Object.values(liveCallsById)) {
    if (call?.status === "live" || call?.status === "starting") {
      upsertLiveCallCard(call);
    }
  }
}

let adminLiveWs = null;
let adminLiveRetryMs = 1500;
let adminLiveReconnectTimer = null;
let adminLiveAuthFailed = false;
let adminCallsRefreshTimer = null;
const liveCallsById = {};

function setAdminLiveStatus(text, kind = "live") {
  if (!authUserLabel || !state.user) return;
  const roleHe = isAdmin() ? "ניהול" : "צפייה";
  const liveBit =
    kind === "busy"
      ? ` · ${text}`
      : kind === "offline"
        ? ` · ${text}`
        : text
          ? ` · ${text}`
          : "";
  authUserLabel.hidden = false;
  authUserLabel.textContent = `${state.user.username} · ${roleHe}${liveBit}`;
  authUserLabel.dataset.liveKind = kind;
}

function scheduleCallsListRefresh(delayMs = 400) {
  if (adminCallsRefreshTimer) clearTimeout(adminCallsRefreshTimer);
  adminCallsRefreshTimer = setTimeout(async () => {
    adminCallsRefreshTimer = null;
    const form = document.getElementById("callsSearch");
    if (!form) return;
    try {
      await searchCalls(form);
      await loadDashboard();
    } catch (_) {
      /* ignore transient refresh errors */
    }
  }, delayMs);
}

function liveCallCardHtml(call) {
  const id = call.call_id || call.id || "";
  const timeOnly = (() => {
    const full = formatDateTime(call.started_at);
    const parts = full.split(", ");
    return parts.length > 1 ? parts[parts.length - 1] : full;
  })();
  const preview = String(call.preview || call.partial_text || call.text || "").trim();
  const status = call.status || "live";
  const badge =
    status === "ended"
      ? `<span class="badge neu">הסתיימה</span>`
      : `<span class="badge pos">חיה</span>`;
  return `
    <article class="card call-card call-card-live" data-call-id="${escapeHtml(id)}" data-live="1" tabindex="0" role="button">
      ${callIdentityHtml(call)}
      <div class="card-meta">
        <span>${escapeHtml(timeOnly)}</span>
        <span>${escapeHtml(extensionLabel(call))}</span>
        ${badge}
      </div>
      <h3>${status === "ended" ? "שיחה שהסתיימה — נשמרת…" : "שיחה חיה עכשיו"}</h3>
      <p class="call-preview-clamp">${escapeHtml(preview || "ממתין לתמליל…")}</p>
      <p class="open-hint">לחץ לפתיחת תמליל חי</p>
    </article>`;
}

function openCallsGroup(group) {
  if (!group) return null;
  const list = group.querySelector(".calls-day-list");
  if (list) list.hidden = false;
  group.classList.remove("is-collapsed");
  const toggle = group.querySelector("[data-day-toggle]");
  if (toggle) toggle.setAttribute("aria-expanded", "true");
  const chevron = group.querySelector(".day-chevron");
  if (chevron) chevron.textContent = "▾";
  return list;
}

function findCallsGroup(key) {
  if (!callsResults) return null;
  return [...callsResults.querySelectorAll(".calls-day-group")].find(
    (group) => (group.dataset.dayKey || "") === key
  ) || null;
}

function makeCallsGroup(key, label, kind) {
  const section = document.createElement("section");
  section.className = "calls-day-group";
  section.dataset.dayKey = key;
  section.dataset.groupKind = kind;
  section.innerHTML = `
    <button type="button" class="calls-day-toggle" data-day-toggle aria-expanded="true">
      <span class="day-label">
        <span>${escapeHtml(label)}</span>
        <span class="day-count">שיחות חיות</span>
      </span>
      <span class="day-chevron" aria-hidden="true">▾</span>
    </button>
    <div class="calls-day-list"></div>`;
  const empty = callsResults.querySelector("p.card");
  if (empty) empty.remove();
  return section;
}

function ensureTodayCallsList() {
  if (!callsResults) return null;
  const today = todayDayKey();
  const group = findCallsGroup(today);
  if (group) return openCallsGroup(group);
  // Empty / filtered list — create today's open group at the top.
  const section = makeCallsGroup(today, formatDayHeading(today), "day");
  callsResults.prepend(section);
  return section.querySelector(".calls-day-list");
}

function ensureCustomerCallsList(call) {
  if (!callsResults) return null;
  const key = callSortCustomerName(call);
  const group = findCallsGroup(key);
  if (group) return openCallsGroup(group);
  const section = makeCallsGroup(key, key, "customer");
  const groups = [...callsResults.querySelectorAll(".calls-day-group")];
  const before = groups.find((item) => compareHebrew(key, item.dataset.dayKey || "") < 0);
  if (before) callsResults.insertBefore(section, before);
  else callsResults.append(section);
  return section.querySelector(".calls-day-list");
}

function ensureLiveCallsList(call) {
  return callsSortMode() === "customer" ? ensureCustomerCallsList(call) : ensureTodayCallsList();
}

function upsertLiveCallCard(call) {
  if (!callsResults || !call) return;
  const id = call.call_id || call.id || "";
  if (!id) return;
  liveCallsById[id] = call;
  const list = ensureLiveCallsList(call);
  if (!list) return;
  const html = liveCallCardHtml(call);
  const existing = callsResults.querySelector(
    `[data-call-id="${CSS.escape(id)}"][data-live="1"]`
  );
  if (existing) {
    const previousGroup = existing.closest(".calls-day-group");
    if (existing.parentElement === list) {
      existing.outerHTML = html;
    } else {
      existing.remove();
      list.insertAdjacentHTML("afterbegin", html);
      if (
        previousGroup &&
        previousGroup.dataset.groupKind === "customer" &&
        !previousGroup.querySelector(".call-card")
      ) {
        previousGroup.remove();
      }
    }
  } else {
    list.insertAdjacentHTML("afterbegin", html);
  }
}

function removeLiveCallCard(callId) {
  if (!callId || !callsResults) return;
  delete liveCallsById[callId];
  const card = callsResults.querySelector(
    `[data-call-id="${CSS.escape(callId)}"][data-live="1"]`
  );
  const group = card?.closest(".calls-day-group");
  card?.remove();
  if (
    group &&
    group.dataset.groupKind === "customer" &&
    !group.querySelector(".call-card")
  ) {
    group.remove();
  }
}

function handleAdminLiveMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "snapshot") {
    const live = (msg.calls || []).filter(
      (c) => c.status === "live" || c.status === "starting"
    );
    const liveIds = new Set(
      live.map((call) => String(call.call_id || call.id || "")).filter(Boolean)
    );
    for (const card of [...document.querySelectorAll("#callsResults .call-card-live")]) {
      const id = card.dataset.callId || "";
      if (id && !liveIds.has(id)) removeLiveCallCard(id);
    }
    for (const call of live) upsertLiveCallCard(call);
    setAdminLiveStatus(
      live.length ? `${live.length} שיחות חיות` : "ממתין לשיחות",
      "live"
    );
    return;
  }
  if (msg.type === "call_started" || msg.type === "call_live") {
    upsertLiveCallCard(msg.call || {});
    setAdminLiveStatus("שיחה חיה", "live");
    return;
  }
  if (msg.type === "partial" || msg.type === "final") {
    const call = msg.call || liveCallsById[msg.call_id] || { call_id: msg.call_id };
    if (msg.text) {
      call.preview = msg.text;
      call.partial_text = msg.text;
      call.text = msg.text;
    }
    call.status = "live";
    upsertLiveCallCard(call);
    setAdminLiveStatus("מתמלל בזמן אמת", "live");
    return;
  }
  if (msg.type === "call_ended") {
    const call = { ...(msg.call || {}), status: "ended" };
    upsertLiveCallCard(call);
    setAdminLiveStatus("שיחה הסתיימה — שומר…", "busy");
    // Persist happens right after end; wait briefly then full CRM refresh.
    scheduleCallsListRefresh(1200);
    return;
  }
  if (msg.type === "call_saved") {
    const id = msg.call_id || msg.call?.call_id || msg.call?.id || "";
    if (id) removeLiveCallCard(id);
    setAdminLiveStatus("ממתין לשיחות", "live");
    scheduleCallsListRefresh(200);
  }
}

function scheduleAdminLiveReconnect(delayMs) {
  if (adminLiveReconnectTimer || adminLiveAuthFailed) return;
  adminLiveReconnectTimer = setTimeout(() => {
    adminLiveReconnectTimer = null;
    connectAdminLiveWs();
  }, delayMs);
}

function markAdminLiveAuthFailed() {
  adminLiveAuthFailed = true;
  if (adminLiveReconnectTimer) {
    clearTimeout(adminLiveReconnectTimer);
    adminLiveReconnectTimer = null;
  }
  try {
    adminLiveWs?.close();
  } catch (_) {}
  setAdminLiveStatus("נדרשת התחברות", "offline");
  goLogin();
}

async function connectAdminLiveWs() {
  if (adminLiveAuthFailed) return;
  const session = await refreshSession();
  if (!session.ok) {
    if (session.expired) markAdminLiveAuthFailed();
    else {
      setAdminLiveStatus("ממתין לשרת…", "busy");
      scheduleAdminLiveReconnect(adminLiveRetryMs);
      adminLiveRetryMs = Math.min(adminLiveRetryMs * 1.6, 10000);
    }
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/live-calls`;
  setAdminLiveStatus("מתחבר…", "busy");
  try {
    adminLiveWs?.close();
  } catch (_) {}
  let opened = false;
  const socket = new WebSocket(url);
  adminLiveWs = socket;
  socket.addEventListener("open", () => {
    if (adminLiveWs !== socket) return;
    opened = true;
    adminLiveRetryMs = 1500;
    adminLiveAuthFailed = false;
    setAdminLiveStatus("ממתין לשיחות", "live");
    try {
      socket.send(JSON.stringify({ type: "ping" }));
    } catch (_) {}
  });
  socket.addEventListener("message", (ev) => {
    if (adminLiveWs !== socket) return;
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (_) {
      return;
    }
    handleAdminLiveMessage(msg);
  });
  socket.addEventListener("close", async (ev) => {
    if (adminLiveWs !== socket || adminLiveAuthFailed) return;
    if (ev.code === 4401 || !opened) {
      const again = await refreshSession();
      if (adminLiveWs !== socket) return;
      if (!again.ok) {
        markAdminLiveAuthFailed();
        return;
      }
    }
    setAdminLiveStatus("נותק — מתחבר מחדש…", "busy");
    scheduleAdminLiveReconnect(adminLiveRetryMs);
    adminLiveRetryMs = Math.min(adminLiveRetryMs * 1.6, 10000);
  });
  socket.addEventListener("error", () => {
    if (adminLiveWs !== socket) return;
    try {
      socket.close();
    } catch (_) {}
  });
}

async function searchCustomers(form) {
  const params = new URLSearchParams(new FormData(form));
  const res = await apiFetch(`/api/admin/customers?${params.toString()}`);
  const data = await res.json();
  renderCustomers(data.items || []);
}

async function loadLexicon() {
  const res = await apiFetch("/api/admin/lexicon");
  const data = await res.json();
  renderLexicon(data.items || []);
}

function renderCorrections(items, stats, train) {
  const showingResolved = document.getElementById("showApprovedCorrections")?.checked;
  if (!showingResolved) {
    items = (items || []).filter(
      (row) => !["approved", "silence"].includes(String(row.status || ""))
    );
  }
  if (asrTrainStatus) {
    const ready = stats?.train_ready
      ? "מוכן לאימון"
      : `חסרים תיקונים (מינימום ${stats?.min_corrections || 30} או ${stats?.min_audio_seconds || 600}s)`;
    const job = train?.job;
    const shownStep = trainStepFromLog(train);
    const jobProgress = shownStep
      ? `צעד ${shownStep.step} מתוך ${shownStep.total}`
      : job?.progress || "";
    const jobLine = job
      ? `עבודה אחרונה: ${job.status} · ${jobProgress}${job.error ? " · " + job.error : ""}`
      : "עדיין לא רץ אימון.";
    const adapter = train?.active_adapter
      ? `אדפטר פעיל: ${train.active_adapter}`
      : "אדפטר: מודל בסיס";
    asrTrainStatus.innerHTML = `
      ${renderTrainProgress(train)}
      <p><strong>${stats?.count || 0}</strong> תיקונים · ${stats?.audio_seconds || 0}s אודיו · ${ready}</p>
      <p>${adapter}</p>
      <p data-train-job>${jobLine}${train?.busy ? " · רץ עכשיו…" : ""}</p>`;
    const log = asrTrainStatus.querySelector(".train-log");
    if (log) log.scrollTop = log.scrollHeight;
  }
  ensureTrainPoll(!!train?.busy || !!train?.score_busy);
  if (asrTrainBtn) {
    asrTrainBtn.disabled = !stats?.train_ready || !!train?.busy;
  }
  if (!correctionsResults) {
    renderCorrectionIndicators(stats, train);
    return;
  }
  if (!items.length) {
    const waiting = Number(stats?.unverified_calls || 0) > 0;
    correctionsResults.innerHTML = waiting
      ? `<p class="live-empty">אין תיקונים שממתינים לאישור.</p>`
      : `<p class="live-empty">אין תיקונים עדיין — לחץ על תור בשיחה ושמור טקסט מתוקן.</p>`;
    renderCorrectionIndicators(stats, train);
    return;
  }
  correctionsResults.innerHTML = items
    .map((row) => {
      const audio = row.clip_path
        ? callPlayerMarkup(
            speakerLabel(row.speaker),
            `/api/admin/corrections/${encodeURIComponent(row.id)}/audio`,
            { preload: "none", deck: "slim" }
          )
        : "";
      const before = (row.before_text || "").trim();
      const quiet = row.status === "silence";
      const after = quiet ? "" : (row.after_text || "").trim();
      // Only show the struck "before" when it actually differs — otherwise the
      // card looks like the same line twice. Long lines stay clamped; the
      // full text opens in the studio.
      const beforeLine =
        before && before !== after
          ? `<div class="correction-before" dir="auto"><span class="correction-tag">לפני</span> ${escapeHtml(before)}</div>`
          : "";
      return `
      <article class="correction-row" data-call-id="${escapeHtml(row.call_id || "")}">
        <div class="correction-meta">${escapeHtml(row.call_id || "")} · ${speakerLabel(row.speaker)} · ${Number(row.t0 || 0).toFixed(1)}–${Number(row.t1 || 0).toFixed(1)}s · ${escapeHtml(row.status || "")}</div>
        ${beforeLine}
        ${quiet ? `<p class="correction-quiet">שקט — האימון הבא ילמד את הקליפ בלי מילים</p>` : ""}
        <label class="correction-edit">
          <span class="correction-tag">אחרי</span>
          <textarea dir="auto" rows="2">${escapeHtml(after)}</textarea>
        </label>
        <div class="correction-actions">
          <button type="button" class="primary-btn" data-role="save-correction" data-id="${escapeHtml(row.id || "")}">שמור</button>
          <button type="button" class="ghost-btn" data-role="silence-correction" data-id="${escapeHtml(row.id || "")}">שקט</button>
          <button type="button" class="ghost-btn" data-role="approve-correction" data-id="${escapeHtml(row.id || "")}">שמור והעלם</button>
          <button type="button" class="ghost-btn" data-role="open-correction">מסך מלא</button>
          ${openCallButton(row.call_id)}
        </div>
        ${audio}
      </article>`;
    })
    .join("");
  bindCallPlayers(correctionsResults);
  renderCorrectionIndicators(stats, train);
}

function scoreClass(gain) {
  const n = Number(gain);
  if (!Number.isFinite(n) || Math.abs(n) < 1) return "";
  return n > 0 ? "stat-up" : "stat-down";
}

function formatScore(value) {
  const n = Number(value);
  return Number.isFinite(n) ? String(Math.round(n)) : "—";
}

function formatGain(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  const rounded = Math.round(n);
  return rounded > 0 ? `+${rounded}` : String(rounded);
}

function renderTrainingChart(history) {
  const clips = Array.isArray(history?.clips) ? history.clips : [];
  const scores = Array.isArray(history?.scores) ? history.scores : [];
  const trains = Array.isArray(history?.trains) ? history.trains : [];
  const timeOf = (value) => {
    const text = String(value || "");
    const iso = text.length === 10 ? `${text}T12:00:00Z` : text;
    const ms = Date.parse(iso);
    return Number.isFinite(ms) ? ms : null;
  };
  const stamp = (ms) => {
    const date = new Date(ms);
    return `${date.getUTCDate()}.${date.getUTCMonth() + 1}`;
  };
  const clipPts = clips
    .map((row) => ({
      t: timeOf(row.t),
      total: Number(row.total) || 0,
      added: Number(row.added) || 0,
    }))
    .filter((row) => row.t != null)
    .sort((a, b) => a.t - b.t);
  const scorePts = scores
    .map((row) => ({
      t: timeOf(row.t),
      score: Number(row.model_score),
      gain: row.gain,
      measured: row.measured,
    }))
    .filter((row) => row.t != null && Number.isFinite(row.score))
    .sort((a, b) => a.t - b.t);
  const trainPts = trains
    .map((row) => ({
      t: timeOf(row.t),
      clips: Number(row.clips) || 0,
    }))
    .filter((row) => row.t != null)
    .sort((a, b) => a.t - b.t);
  const times = [...clipPts, ...scorePts, ...trainPts].map((row) => row.t);
  if (!times.length) return "";
  let minT = Math.min(...times);
  let maxT = Math.max(...times);
  if (minT === maxT) {
    minT -= 86400000;
    maxT += 86400000;
  }
  const maxClip = Math.max(1, ...clipPts.map((row) => row.total), ...trainPts.map((row) => row.clips));
  const width = 640;
  const height = 210;
  const left = 36;
  const right = 42;
  const top = 16;
  const bottom = 30;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const xOf = (t) => left + ((t - minT) / (maxT - minT)) * plotW;
  const yClip = (value) => top + plotH - (value / maxClip) * plotH;
  const yScore = (value) => top + plotH - (Math.max(0, Math.min(100, value)) / 100) * plotH;
  const poly = (rows, y) => rows.map((row) => `${xOf(row.t).toFixed(1)},${y(row).toFixed(1)}`).join(" ");
  const grid = [0, 0.5, 1]
    .map((part) => {
      const y = (top + plotH * (1 - part)).toFixed(1);
      return `<line x1="${left}" y1="${y}" x2="${width - right}" y2="${y}" class="train-grid" />`;
    })
    .join("");
  const scoreAxis = [0, 50, 100]
    .map((value) => `<text x="${left - 6}" y="${(yScore(value) + 3).toFixed(1)}" class="train-axis score-axis">${value}</text>`)
    .join("");
  const clipMarks = [...new Set([0, Math.round(maxClip / 2), maxClip])];
  const clipAxis = clipMarks
    .map((value) => `<text x="${width - right + 6}" y="${(yClip(value) + 3).toFixed(1)}" class="train-axis">${value}</text>`)
    .join("");
  let lastLabel = -999;
  const dateLabels = [...clipPts.map((row) => row.t), ...scorePts.map((row) => row.t)]
    .sort((a, b) => a - b)
    .filter((t) => {
      const x = xOf(t);
      if (x - lastLabel < 48) return false;
      lastLabel = x;
      return true;
    })
    .map((t) => `<text x="${xOf(t).toFixed(1)}" y="${height - 8}" class="train-axis train-date">${stamp(t)}</text>`)
    .join("");
  const clipLine = clipPts.length > 1
    ? `<polyline points="${poly(clipPts, (row) => yClip(row.total))}" class="train-line-clips" />`
    : "";
  const clipDots = clipPts
    .map((row) => {
      const title = `${stamp(row.t)} · ${row.total} נקודות · ${row.added} חדשות`;
      return `<circle cx="${xOf(row.t).toFixed(1)}" cy="${yClip(row.total).toFixed(1)}" r="3.2" class="train-dot-clips"><title>${escapeHtml(title)}</title></circle>`;
    })
    .join("");
  const scoreLine = scorePts.length > 1
    ? `<polyline points="${poly(scorePts, (row) => yScore(row.score))}" class="train-line-score" />`
    : "";
  const scoreDots = scorePts
    .map((row) => {
      const gain = row.gain == null ? "" : ` · ${formatGain(row.gain)}`;
      const measured = row.measured ? ` · ${row.measured} קליפים נמדדו` : "";
      const title = `${stamp(row.t)} · ציון ${formatScore(row.score)}${gain}${measured}`;
      const x = xOf(row.t).toFixed(1);
      const y = yScore(row.score).toFixed(1);
      return `<g><circle cx="${x}" cy="${y}" r="4.5" class="train-dot-score"><title>${escapeHtml(title)}</title></circle><text x="${x}" y="${(Number(y) - 8).toFixed(1)}" class="train-score-label">${escapeHtml(formatScore(row.score))}</text></g>`;
    })
    .join("");
  const trainDots = trainPts
    .map((row) => {
      const title = `אימון ${stamp(row.t)} · ${row.clips} נקודות`;
      return `<circle cx="${xOf(row.t).toFixed(1)}" cy="${yClip(row.clips).toFixed(1)}" r="5.5" class="train-dot-run"><title>${escapeHtml(title)}</title></circle>`;
    })
    .join("");
  return `
    <figure class="train-chart">
      <figcaption class="train-chart-legend">
        <span><i class="swatch swatch-clips"></i> נקודות אימון</span>
        <span><i class="swatch swatch-score"></i> ציון המודל</span>
        <span><i class="swatch swatch-run"></i> אימון שהסתיים</span>
      </figcaption>
      <p class="loss-axis-note">מספר הקליפים שנמדדו מופיע בתיאור של כל נקודת ציון. נקודות עם מספר קליפים שונה נמדדו על קבוצות שונות.</p>
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="נקודות אימון וציון לאורך זמן" dir="ltr">
        ${grid}${clipLine}${trainDots}${clipDots}${scoreLine}${scoreDots}${scoreAxis}${clipAxis}${dateLabels}
      </svg>
    </figure>`;
}

let trainPollTimer = 0;

function formatTrainClock(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function trainElapsedSeconds(train) {
  const progress = train?.progress || {};
  if (Number(progress.elapsed_s) > 0) return Number(progress.elapsed_s);
  const started = Date.parse(train?.job?.created_at || "");
  if (!Number.isFinite(started)) return 0;
  const end = train?.busy ? Date.now() : Date.parse(train?.job?.updated_at || "") || Date.now();
  return Math.max(0, (end - started) / 1000);
}

function baselineLabel(score) {
  return score?.baseline === "base_model" ? "מודל בסיס" : "מקור";
}

function headlineScore(score, value, signed = false) {
  // Gains over the base model are small, so keep one decimal.
  if (score?.baseline !== "base_model" || value == null || !Number.isFinite(Number(value))) {
    return signed ? formatGain(value) : formatScore(value);
  }
  const n = Number(value);
  return `${signed && n > 0 ? "+" : ""}${n.toFixed(1)}`;
}

function runSummaryLines(train) {
  const lines = [];
  const run = train?.run_summary;
  const score = train?.score || {};
  if (run) {
    lines.push(`בדיקת איכות: ${run.dropped || 0} קליפים סוננו, ${run.flagged || 0} סומנו לבדיקה.`);
    if (run.best_pass) {
      const vals = (run.passes || []).filter((row) => row.val_loss != null).map((row) => `מעבר ${row.pass}: ${Number(row.val_loss).toFixed(3)}`);
      const start = run.initial_val_loss != null ? `לפני האימון ${Number(run.initial_val_loss).toFixed(3)}, ` : "";
      lines.push(`נבחר מעבר ${run.best_pass} מתוך ${(run.passes || []).length} לפי ${run.validation_clips} קליפי אימות. loss אימות: ${start}${vals.join(", ")}.`);
    }
    const d = run.decision;
    if (d?.error) lines.push(`המדידה נכשלה והמודל הפעיל לא הוחלף: ${d.error}`);
    else if (d) {
      const versus = d.against ? `האדפטר ${d.against}` : "מודל הבסיס";
      lines.push(`${d.activated ? "האדפטר החדש הופעל" : "האדפטר החדש לא הופעל ונשמר בדיסק"}: ${Number(d.candidate_score).toFixed(1)} מול ${Number(d.against_score).toFixed(1)} של ${versus}, על ${d.measured} קליפים זהים.`);
      if (d.verdict === "within_noise") lines.push(`השיפור (${headlineScore({ baseline: "base_model" }, d.delta, true)}) קטן מכדי להבדיל אותו מרעש המדידה, ולכן המודל הפעיל נשאר.`);
      else if (d.verdict === "not_better" && Number(d.delta_high) > 0) lines.push("הפער בין המודלים נמצא בטווח רעש המדידה, כלומר הדיוק שלהם דומה.");
      if (d.remeasured) lines.push("ההשוואה חושבה מחדש על שיחות תקן הזהב הנוכחיות.");
      if (d.excluded_calls?.length) lines.push(`שיחות שהוצאו מההשוואה כי אחד המודלים אומן עליהן: ${d.excluded_calls.join(", ")}.`);
    }
  }
  const excluded = (score.excluded_calls || []).filter((id) => !(run?.decision?.excluded_calls || []).includes(id));
  if (excluded.length) lines.push(`שיחות שהוצאו מהמדידה כי המודל אומן עליהן: ${excluded.join(", ")}.`);
  if (score.baseline === "base_model" && score.model_score != null) {
    if (score.wer != null) lines.push(`שגיאות מילים (WER): ${Number(score.wer).toFixed(1)}% במודל הפעיל, ${Number(score.base_wer).toFixed(1)}% במודל הבסיס.`);
    if (score.weighted_score != null) lines.push(`ציון משוקלל לפי אורך: ${Number(score.weighted_score).toFixed(1)} במודל הפעיל, ${Number(score.base_weighted_score).toFixed(1)} במודל הבסיס.`);
    const c = score.comparison;
    if (c && !(run?.decision?.activated && run.decision.against === c.adapter)) {
      lines.push(`מול האדפטר הקודם ${c.adapter} על ${c.shared} קליפים משותפים: ${Number(c.model_score).toFixed(1)} לעומת ${Number(c.previous_score).toFixed(1)}.`);
    }
  }
  return lines;
}

function openCallButton(callId, label = "לשיחה") {
  if (!callId) return "";
  const id = escapeHtml(String(callId));
  return `<button type="button" class="ghost-btn open-call-btn" data-role="open-call" data-open-call="${id}" aria-label="לשיחה ${id}" title="פתח את השיחה ${id}">${label}</button>`;
}

function adviceLine(text, callIds = []) {
  const ids = callIds.filter(Boolean);
  if (!ids.length) return `<p>${escapeHtml(text)}</p>`;
  const buttons = ids.map((id) => openCallButton(id, ids.length > 1 ? `לשיחה <bdi>${escapeHtml(String(id))}</bdi>` : "לשיחה")).join("");
  return `<div class="advice-call-line"><p>${escapeHtml(text)}</p><span class="advice-call-actions">${buttons}</span></div>`;
}

function renderRunSummary(train) {
  const lines = runSummaryLines(train);
  if (!lines.length) return "";
  const excluded = [...new Set([...(train?.run_summary?.decision?.excluded_calls || []), ...(train?.score?.excluded_calls || [])])];
  const callsIn = (line) => (line.startsWith("שיחות שהוצאו") ? excluded.filter((id) => line.includes(id)) : []);
  return `<div class="loss-advice" data-role="run-summary"><h4>סיכום האימון והמדידה</h4>${lines.map((line) => adviceLine(line, callsIn(line))).join("")}</div>`;
}

function plannedTrainSteps(train) {
  const progress = train?.progress || {};
  const text = [...(progress.log || []), progress.message || "", train?.job?.progress || ""].join("\n");
  const match = text.match(/(\d+)\s+צעדים/);
  return match ? Number(match[1]) : 0;
}

function trainStepFromLog(train) {
  const planned = plannedTrainSteps(train);
  const log = Array.isArray(train?.progress?.log) ? train.progress.log : [];
  for (let index = log.length - 1; index >= 0; index -= 1) {
    const match = String(log[index] || "").match(/צעד\s+(\d+)\s+מתוך\s+(\d+)/);
    if (!match) continue;
    const total = Number(match[2]);
    if (planned && total !== planned) continue;
    return { step: Number(match[1]), total };
  }
  return null;
}

const LOSS_REVIEW_LEVEL = 1.5;

function lossPointsFromLog(log) {
  const points = new Map();
  for (const line of log || []) {
    const match = String(line || "").trim().match(/^צעד\s+(\d+)\s+מתוך\s+(\d+)\s+·\s+loss\s+([-+0-9.]+)/);
    if (!match) continue;
    points.set(Number(match[1]), {
      step: Number(match[1]),
      total: Number(match[2]),
      loss: Number(match[3]),
    });
  }
  return [...points.values()].sort((a, b) => a.step - b.step);
}

function trainingRunShape(log, points) {
  let clips = null;
  let passes = 4;
  let total = points.length ? points[points.length - 1].total : 0;
  for (const line of log || []) {
    const match = String(line || "").match(/מאמן LoRA · (\d+) קטעים · (\d+) מעברים · (\d+) צעדים/);
    if (!match) continue;
    clips = Number(match[1]);
    passes = Math.max(1, Number(match[2]));
    total = Number(match[3]) || total;
  }
  return { clips, passes, total };
}

function summarizeLossPasses(points, total, passes) {
  if (!total || !points.length) return [];
  const span = Math.max(1, Math.ceil(total / passes));
  const rows = [];
  for (let index = 0; index < passes; index += 1) {
    const start = index * span + 1;
    const end = Math.min(total, (index + 1) * span);
    if (start > total) break;
    const inside = points.filter((point) => point.step >= start && point.step <= end);
    const values = inside.map((point) => point.loss);
    let mean = null;
    let stdev = null;
    if (values.length) {
      mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      stdev = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
    }
    rows.push({
      pass: index + 1,
      start,
      end,
      steps: values.length,
      complete: inside.length > 0 && inside[inside.length - 1].step >= end,
      mean,
      stdev,
      high: values.filter((value) => value >= LOSS_REVIEW_LEVEL).length,
    });
  }
  return rows;
}

function currentLossSeries(train) {
  const progress = train?.progress || {};
  const log = Array.isArray(progress.log) ? progress.log : [];
  const served = train?.loss_series;
  const points = Array.isArray(served?.points) && served.points.length && served.job_id === progress.job_id
    ? served.points
    : lossPointsFromLog(log);
  const shape = trainingRunShape(log, points);
  const total = Number(served?.total) || shape.total;
  const passes = Number(served?.passes) || shape.passes;
  return {
    jobId: progress.job_id || "",
    points,
    total,
    passes,
    clips: served?.training_clips ?? shape.clips,
    summary: summarizeLossPasses(points, total, passes),
  };
}

function passOfStep(step, total, passes) {
  const span = Math.max(1, Math.ceil((total || step) / Math.max(1, passes)));
  return Math.min(passes, Math.max(1, Math.ceil(step / span)));
}

function fmtLoss(value) {
  return value == null || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(3);
}

function renderLossMetrics(series, train) {
  const points = series.points;
  if (!points.length) return "";
  const latest = points[points.length - 1];
  const reached = series.summary.filter((row) => row.steps > 0);
  const current = reached[reached.length - 1];
  const previous = reached.length > 1 ? reached[reached.length - 2] : null;
  const delta = current && previous && current.mean != null && previous.mean != null
    ? current.mean - previous.mean
    : null;
  const score = train?.score || {};
  const adapterName = String(train?.active_adapter || "").split("/").pop();
  const scoredName = String(score.adapter || "").split("/").pop();
  const scoreMatches = score.model_score != null && (!adapterName || !scoredName || adapterName === scoredName);
  const cards = [
    {
      value: fmtLoss(latest.loss),
      label: `loss בצעד ${latest.step}`,
      hint: "ממוצע של 4 קליפים בצעד הזה",
    },
    {
      value: fmtLoss(current?.mean),
      label: current ? `ממוצע מעבר ${current.pass}` : "ממוצע המעבר",
      hint: current ? `צעדים ${current.start}–${Math.min(current.end, latest.step)}${current.complete ? "" : " · המעבר עדיין רץ"}` : "",
    },
    {
      value: delta == null ? "—" : `${delta > 0 ? "+" : ""}${delta.toFixed(3)}`,
      label: previous && current ? `שינוי ממעבר ${previous.pass} למעבר ${current.pass}` : "שינוי בין מעברים",
      hint: delta == null ? "יופיע אחרי המעבר השני" : delta < 0 ? "ה־loss ירד, ההתאמה לקליפי האימון השתפרה" : "ה־loss עלה לעומת המעבר הקודם",
      tone: delta == null ? "" : delta < 0 ? "is-good" : delta > 0.02 ? "is-warn" : "",
    },
    {
      value: scoreMatches ? Number(score.model_score).toFixed(1) : "—",
      label: "ציון מול תקן זהב",
      hint: scoreMatches
        ? `${score.measured || 0} קליפים שנשמרו מחוץ לאימון · ${baselineLabel(score)} ${Number(score.old_score).toFixed(1)}`
        : train?.score_busy ? "המדידה רצה עכשיו" : "המדידה תופיע בסיום האימון",
    },
  ];
  return `
    <div class="loss-metrics">
      ${cards.map((card) => `
        <div class="loss-metric ${card.tone || ""}">
          <strong dir="ltr">${escapeHtml(card.value)}</strong>
          <span>${escapeHtml(card.label)}</span>
          ${card.hint ? `<small>${escapeHtml(card.hint)}</small>` : ""}
        </div>`).join("")}
    </div>`;
}

function renderLossChart(series, train) {
  const points = series.points;
  if (points.length < 2) return "";
  const total = Math.max(series.total || 0, points[points.length - 1].step);
  const passes = series.passes || 4;
  const width = 720;
  const height = 260;
  const left = 42;
  const right = 16;
  const top = 22;
  const bottom = 34;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const span = Math.max(1, Math.ceil(total / passes));
  const window = span;
  const smooth = points.map((point, index) => {
    const from = Math.max(0, index - window + 1);
    const slice = points.slice(from, index + 1);
    return { step: point.step, loss: slice.reduce((sum, item) => sum + item.loss, 0) / slice.length };
  });
  const maxLoss = Math.max(LOSS_REVIEW_LEVEL + 0.5, ...points.map((point) => point.loss));
  const yMax = Math.ceil(maxLoss * 2) / 2;
  const xOf = (step) => left + ((step - 1) / Math.max(1, total - 1)) * plotW;
  const yOf = (loss) => top + plotH - (Math.max(0, Math.min(yMax, loss)) / yMax) * plotH;
  const line = (rows) => rows.map((row) => `${xOf(row.step).toFixed(1)},${yOf(row.loss).toFixed(1)}`).join(" ");

  const yTicks = [];
  for (let value = 0; value <= yMax + 1e-9; value += 0.5) yTicks.push(value);
  const grid = yTicks.map((value) => {
    const y = yOf(value).toFixed(1);
    return `<line x1="${left}" y1="${y}" x2="${width - right}" y2="${y}" class="train-grid" />
      <text x="${left - 6}" y="${(Number(y) + 4).toFixed(1)}" class="train-axis score-axis">${value.toFixed(1)}</text>`;
  }).join("");

  const bands = [];
  for (let index = 0; index < passes; index += 1) {
    const start = index * span + 1;
    const end = Math.min(total, (index + 1) * span);
    if (start > total) break;
    const x1 = index === 0 ? left : xOf(start - 0.5);
    const x2 = index === passes - 1 ? width - right : xOf(end + 0.5);
    if (index % 2 === 1) {
      bands.push(`<rect x="${x1.toFixed(1)}" y="${top}" width="${Math.max(0, x2 - x1).toFixed(1)}" height="${plotH}" class="loss-pass-band" />`);
    }
    if (index > 0) {
      bands.push(`<line x1="${x1.toFixed(1)}" y1="${top}" x2="${x1.toFixed(1)}" y2="${top + plotH}" class="loss-pass-line" />`);
    }
    bands.push(`<text x="${((x1 + x2) / 2).toFixed(1)}" y="${top + 14}" class="train-axis loss-pass-label">מעבר ${index + 1}</text>`);
  }

  const previousRuns = (Array.isArray(train?.loss_runs) ? train.loss_runs : [])
    .filter((run) => run.job_id && run.job_id !== series.jobId && Array.isArray(run.points) && run.points.length > 1)
    .slice(0, 1);
  const previousLines = previousRuns.map((run) => {
    const runTotal = Number(run.total) || run.points[run.points.length - 1].step;
    const mapped = run.points.map((point) => ({
      step: 1 + ((point.step - 1) / Math.max(1, runTotal - 1)) * (total - 1),
      loss: Number(point.loss),
    }));
    const runSpan = Math.max(1, Math.ceil(runTotal / (Number(run.passes) || 4)));
    const smoothed = mapped.map((point, index) => {
      const slice = mapped.slice(Math.max(0, index - runSpan + 1), index + 1);
      return { step: point.step, loss: slice.reduce((sum, item) => sum + item.loss, 0) / slice.length };
    });
    return `<polyline points="${line(smoothed)}" class="loss-line-previous"><title>ריצה קודמת ${escapeHtml(run.job_id)}</title></polyline>`;
  }).join("");

  const thresholdY = yOf(LOSS_REVIEW_LEVEL).toFixed(1);
  const dots = points.map((point) => {
    const pass = passOfStep(point.step, total, passes);
    const high = point.loss >= LOSS_REVIEW_LEVEL && pass > 1;
    return `<circle cx="${xOf(point.step).toFixed(1)}" cy="${yOf(point.loss).toFixed(1)}" r="${high ? 3.4 : 2}" class="${high ? "loss-dot-high" : "loss-dot"}"><title>צעד ${point.step} · מעבר ${pass} · loss ${point.loss.toFixed(3)}</title></circle>`;
  }).join("");

  const xLabels = [1];
  for (let index = 1; index <= passes; index += 1) xLabels.push(Math.min(total, index * span));
  const xAxis = [...new Set(xLabels)].map((step) =>
    `<text x="${xOf(step).toFixed(1)}" y="${height - 10}" class="train-axis train-date">${step}</text>`
  ).join("");

  const summaryText = series.summary
    .filter((row) => row.mean != null)
    .map((row) => `מעבר ${row.pass}: ממוצע ${row.mean.toFixed(3)}`)
    .join(", ");

  return `
    <figure class="train-chart loss-chart">
      <figcaption class="train-chart-legend">
        <span><i class="swatch loss-swatch-raw"></i> loss בכל צעד</span>
        <span><i class="swatch loss-swatch-smooth"></i> ממוצע נע על פני מעבר</span>
        <span><i class="swatch loss-swatch-high"></i> צעד מעל ${LOSS_REVIEW_LEVEL} אחרי המעבר הראשון</span>
        <span><i class="swatch loss-swatch-threshold"></i> סף ${LOSS_REVIEW_LEVEL} לרישום קליפים לבדיקה</span>
        ${previousRuns.length ? `<span><i class="swatch loss-swatch-previous"></i> ממוצע נע של הריצה הקודמת</span>` : ""}
      </figcaption>
      <svg viewBox="0 0 ${width} ${height}" role="img" dir="ltr" aria-label="${escapeHtml(`loss לפי צעד לאורך ${total} צעדים. ${summaryText}`)}">
        ${bands}
        ${grid}
        <line x1="${left}" y1="${thresholdY}" x2="${width - right}" y2="${thresholdY}" class="loss-threshold" />
        <text x="${width - right - 4}" y="${(Number(thresholdY) - 5).toFixed(1)}" class="train-axis loss-threshold-label">1.5</text>
        ${previousLines}
        <polyline points="${line(points)}" class="loss-line-raw" />
        ${dots}
        <polyline points="${line(smooth)}" class="loss-line-smooth" />
        ${xAxis}
      </svg>
      <p class="loss-axis-note">ציר אופקי: מספר הצעד · ציר אנכי: loss</p>
    </figure>`;
}

function renderPassComparison(series) {
  const rows = series.summary.filter((row) => row.mean != null);
  if (!rows.length) return "";
  const maxMean = Math.max(...rows.map((row) => row.mean), 0.1);
  return `
    <div class="loss-passes" role="group" aria-label="ממוצע loss בכל מעבר">
      <h4>ממוצע loss בכל מעבר</h4>
      ${rows.map((row) => `
        <div class="loss-pass-row">
          <span class="loss-pass-name">מעבר ${row.pass}${row.complete ? "" : " · רץ"}</span>
          <span class="loss-pass-track" aria-hidden="true"><span class="loss-pass-fill" style="width:${Math.max(2, (row.mean / maxMean) * 100).toFixed(1)}%"></span></span>
          <strong dir="ltr">${row.mean.toFixed(3)}</strong>
          <span class="loss-pass-detail">פיזור ${fmtLoss(row.stdev)} · ${row.high} צעדים מעל ${LOSS_REVIEW_LEVEL}</span>
        </div>`).join("")}
      <p class="loss-axis-note">פיזור הוא סטיית התקן של ה־loss בין הצעדים במעבר. פיזור קטן יותר פירושו שהצעדים קרובים יותר זה לזה.</p>
    </div>`;
}

function goldScoresByCall(score) {
  const groups = new Map();
  for (const sample of Array.isArray(score?.samples) ? score.samples : []) {
    const id = String(sample.call_id || "");
    if (!id) continue;
    const group = groups.get(id) || { call_id: id, count: 0, model: 0, source: 0, worse: 0 };
    group.count += 1;
    group.model += Number(sample.model_score) || 0;
    group.source += Number(sample.old_score) || 0;
    if (Number(sample.gain) <= -1) group.worse += 1;
    groups.set(id, group);
  }
  return [...groups.values()].map((group) => ({
    ...group,
    model: group.model / group.count,
    source: group.source / group.count,
  }));
}

function renderGoldCallScores(train) {
  const score = train?.score || {};
  if (score.model_score == null) return "";
  const groups = goldScoresByCall(score);
  if (!groups.length) return "";
  const adapterName = String(train?.active_adapter || "").split("/").pop();
  const scoredName = String(score.adapter || "").split("/").pop();
  const stale = adapterName && scoredName && adapterName !== scoredName;
  return `
    <div class="loss-gold">
      <h4>ציון מול תקן הזהב לפי שיחה</h4>
      <p class="loss-axis-note">הציון הכללי ${Number(score.model_score).toFixed(1)} הוא ממוצע של ${score.measured || 0} קליפים. כל קליפ מקבל משקל שווה.${stale ? ` המדידה שייכת לאדפטר ${escapeHtml(scoredName)}.` : ""}</p>
      <div class="loss-gold-grid">
        ${groups.map((group) => `
          <button type="button" class="loss-gold-call ${group.model < 80 ? "is-warn" : ""}" data-role="open-call" data-open-call="${escapeHtml(group.call_id)}" title="פתח את השיחה">
            <span class="loss-gold-id" dir="ltr">${escapeHtml(group.call_id)}</span>
            <strong dir="ltr">${group.model.toFixed(1)}</strong>
            <span>${group.count} קליפים · ${baselineLabel(score)} ${group.source.toFixed(1)} · ${group.worse} ירדו</span>
            <span class="loss-gold-open">לשיחה ←</span>
          </button>`).join("")}
      </div>
    </div>`;
}

function repeatedHardClips(log) {
  const lines = (log || []).map((line) => String(line || ""));
  let start = -1;
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    if (lines[index].startsWith("קליפים שחזרו עם loss גבוה")) {
      start = index;
      break;
    }
  }
  if (start < 0) return [];
  const clips = [];
  for (const line of lines.slice(start + 1)) {
    const match = line.match(/^(\S+) · (\d+) פעמים · loss ([0-9.]+) · «(.*)»$/);
    if (!match) {
      if (clips.length) break;
      continue;
    }
    clips.push({ call_id: match[1], hits: Number(match[2]), loss: Number(match[3]), text: match[4] });
  }
  return clips;
}

function runHardClips(train) {
  const fresh = train?.run_summary?.hard_clips;
  if (Array.isArray(fresh) && !train?.busy) return fresh;
  return repeatedHardClips(train?.progress?.log || []);
}

function renderHardClips(train) {
  const clips = runHardClips(train).slice(0, 12);
  if (!clips.length) return "";
  return `
    <div class="loss-hard">
      <div class="loss-hard-head">
        <h4>קליפים שחזרו עם loss גבוה</h4>
        <button type="button" class="ghost-btn" data-role="open-review-from-loss">פתח את אשף בדיקת הקליפים</button>
      </div>
      <ul>
        ${clips.map((clip) => `
          <li>
            <button type="button" class="loss-hard-item" data-role="open-review-from-loss">
              <span dir="ltr">${escapeHtml(clip.call_id)} · ${clip.hits} פעמים · loss ${clip.loss.toFixed(2)}</span>
              <span dir="auto">«${escapeHtml(clip.text)}»</span>
            </button>
            ${openCallButton(clip.call_id)}
          </li>`).join("")}
      </ul>
    </div>`;
}

function lossRecommendation(series, train) {
  const done = series.summary.filter((row) => row.complete && row.mean != null);
  const hard = runHardClips(train);
  const parts = [];
  if (done.length >= 2) {
    const last = done[done.length - 1];
    const before = done[done.length - 2];
    const change = before.mean - last.mean;
    if (Math.abs(change) < 0.1) {
      parts.push(`ממוצע ה־loss ירד מ־${before.mean.toFixed(3)} במעבר ${before.pass} ל־${last.mean.toFixed(3)} במעבר ${last.pass}, שינוי של ${Math.abs(change).toFixed(3)} בלבד. מעברים נוספים על אותם קליפים צפויים לשנות מעט.`);
    } else if (change > 0) {
      parts.push(`ממוצע ה־loss ירד מ־${before.mean.toFixed(3)} במעבר ${before.pass} ל־${last.mean.toFixed(3)} במעבר ${last.pass}. ההתאמה לקליפי האימון עדיין משתפרת.`);
    } else {
      parts.push(`ממוצע ה־loss עלה מ־${before.mean.toFixed(3)} במעבר ${before.pass} ל־${last.mean.toFixed(3)} במעבר ${last.pass}.`);
    }
  }
  if (hard.length && !train?.busy) {
    parts.push(`${hard.length} קליפים חזרו עם loss גבוה. כדאי לבדוק באשף בדיקת הקליפים שהטקסט שלהם תואם לשמע לפני אימון נוסף.`);
  }
  const score = train?.score || {};
  const groups = goldScoresByCall(score).filter((group) => group.model < 80);
  for (const group of groups) {
    parts.push({ callId: group.call_id, text: `שיחת תקן הזהב ${group.call_id} קיבלה ציון ${group.model.toFixed(1)} על ${group.count} קליפים, ו־${group.worse} מהם ירדו לעומת ${score.baseline === "base_model" ? "מודל הבסיס" : "המקור"}. בדקו את הטקסט השמור שלה.` });
  }
  const scores = (Array.isArray(train?.history?.scores) ? train.history.scores : []).filter((row) => !row.rejected);
  if (scores.length >= 2 && score.model_score != null) {
    const latest = scores[scores.length - 1];
    const previous = scores[scores.length - 2];
    if (Number(latest.measured) !== Number(previous.measured)) {
      parts.push(`המדידה הקודמת, ${Number(previous.model_score).toFixed(1)}, נעשתה על ${previous.measured} קליפים, והנוכחית, ${Number(latest.model_score).toFixed(1)}, על ${latest.measured} קליפים. השוו לפי הציון של כל שיחה.`);
    } else if (Number(latest.model_score) < Number(previous.model_score) - 0.5) {
      parts.push(`הציון מול תקן הזהב ירד מ־${Number(previous.model_score).toFixed(1)} ל־${Number(latest.model_score).toFixed(1)} על אותו מספר קליפים.`);
    }
  }
  if (!parts.length) return "";
  return `<div class="loss-advice"><h4>מה כדאי לעשות בהמשך</h4>${parts.map((part) => (part.callId ? adviceLine(part.text, [part.callId]) : adviceLine(part))).join("")}</div>`;
}

function renderLossPanel(train) {
  const series = currentLossSeries(train);
  if (!series.points.length) return "";
  const log = Array.isArray(train?.progress?.log) ? train.progress.log : [];
  return `
    <section class="loss-panel" aria-label="ניתוח loss באימון">
      ${renderLossMetrics(series, train)}
      ${renderRunSummary(train)}
      ${renderLossChart(series, train)}
      ${renderPassComparison(series)}
      <div class="loss-explain">
        <h4>מה המשמעות של loss</h4>
        <p>ה־loss מודד עד כמה המודל מתאים לטקסט השמור של קליפי האימון. כל ערך בצעד הוא ממוצע של 4 קליפים. ערך נמוך יותר פירושו שהמודל נתן הסתברות גבוהה יותר לטקסט השמור.</p>
        <p>אין ערך loss אחד שנחשב טוב בכל אימון. מה שחשוב הוא שממוצע המעבר יורד ממעבר למעבר, ושהפיזור בין הצעדים מצטמצם. צעד בודד קופץ כי בכל צעד נכנסים 4 קליפים אחרים.</p>
        ${log.some((line) => String(line).startsWith("בדיקת איכות:"))
          ? "<p>סדר הקליפים מתערבב בכל מעבר. קו 1.5 מסמן צעדים קשים בגרף. ה־loss נשמר גם לכל קליפ בנפרד, וקליפ שנשאר גבוה בהרבה מהממוצע ביותר ממעבר אחד מופיע ברשימת הבדיקה. פורמט האימון השתנה, ולכן אין להשוות את ערכי ה־loss לריצות ישנות.</p>"
          : "<p>קו 1.5 הוא הסף שממנו, אחרי המעבר הראשון, הלוג רושם את ארבעת הקליפים של הצעד לבדיקה. loss גבוה שחוזר באותם קליפים מצביע על טקסט שכדאי להשוות לשמע.</p>"}
        <p>הדיוק של התמלול נמדד בציון מול שיחות תקן הזהב, שנשמרות מחוץ לאימון. הציון הוא מ־0 עד 100, ו־100 פירושו התאמה מלאה לטקסט המתוקן.</p>
      </div>
      ${lossRecommendation(series, train)}
      ${renderGoldCallScores(train)}
      ${renderHardClips(train)}
    </section>`;
}

function renderTrainProgress(train) {
  const job = train?.job || {};
  const progress = train?.progress || {};
  const busy = !!train?.busy;
  const interrupted = !busy && (job.status === "running" || job.status === "queued" || job.progress === "האימון נעצר");
  const rawLog = Array.isArray(progress.log) ? progress.log.filter(Boolean) : [];
  const planned = plannedTrainSteps(train);
  const log = rawLog.filter((line) => {
    const match = String(line).match(/צעד\s+\d+\s+מתוך\s+(\d+)/);
    return !match || !planned || Number(match[1]) === planned;
  });
  if (!busy && !interrupted && !log.length && !progress.message) return "";
  const fromLog = trainStepFromLog(train);
  const step = fromLog ? fromLog.step : Number(progress.step || 0);
  const total = fromLog ? fromLog.total : planned || Number(progress.total || 0);
  const percent = total ? Math.max(0, Math.min(100, Math.round((100 * step) / total))) : busy ? 0 : 100;
  const elapsed = trainElapsedSeconds(train);
  const reportedEta = Number(progress.eta_s);
  const eta =
    Number.isFinite(reportedEta) && reportedEta > 0
      ? reportedEta
      : busy && step > 0 && total > step && elapsed > 0
        ? (elapsed * (total - step)) / step
        : 0;
  const loss = progress.loss;
  const avg = progress.avg_loss;
  const score = train?.score || {};
  const adapterName = String(train?.active_adapter || "").split("/").pop();
  const scoredName = String(score.adapter || "").split("/").pop();
  const measuredHere = score.model_score != null && adapterName && scoredName === adapterName;
  let measureLine = "";
  if (busy && String(job.progress || "").startsWith("מודד")) measureLine = "מודד את האדפטר החדש מול המודל הפעיל…";
  else if (train?.score_busy) measureLine = "המדידה של האדפטר הזה רצה עכשיו.";
  else if (measuredHere) {
    measureLine = `מדידת המודל הפעיל: ${baselineLabel(score)} ${score.old_score} · מודל ${score.model_score} · שיפור ${score.gain}. ה־loss האחרון הוא חלון הדיווח.`;
  } else if (!busy && job.status === "done") {
    measureLine = "המדידה של האדפטר הזה עוד לא נשמרה.";
  }
  const title = busy ? "אימון רץ" : interrupted ? "האימון נעצר" : job.status === "error" ? "האימון נכשל" : "אימון אחרון";
  const stepLine = total
    ? `צעד ${step} מתוך ${total} · ${percent}%`
    : progress.message || job.progress || "ממתין לעדכון התקדמות";
  const details = [
    loss != null && Number.isFinite(Number(loss)) ? `loss ${Number(loss).toFixed(3)}` : "",
    avg != null && Number.isFinite(Number(avg)) ? `ממוצע ${Number(avg).toFixed(3)}` : "",
    elapsed ? `עברו ${formatTrainClock(elapsed)}` : "",
    busy && Number.isFinite(eta) && eta > 0 ? `נשארו כ־${formatTrainClock(eta)}` : "",
  ].filter(Boolean);
  const lines = log.length ? log : [progress.message || job.progress || ""].filter(Boolean);
  return `
    <div class="train-progress" role="status" aria-live="polite">
      <div class="train-progress-head">
        <strong>${escapeHtml(title)}</strong>
        <span>${escapeHtml(stepLine)}</span>
      </div>
      <div class="train-progress-track" aria-hidden="true">
        <div class="train-progress-fill" style="width:${percent}%"></div>
      </div>
      ${details.length ? `<p class="train-progress-meta">${escapeHtml(details.join(" · "))}</p>` : ""}
      ${measureLine ? `<p class="train-progress-meta">${escapeHtml(measureLine)}</p>` : ""}
      ${renderLossPanel(train)}
      <pre class="train-log" dir="rtl">${escapeHtml(lines.join("\n"))}</pre>
      <div class="train-log-actions">
        <button type="button" class="ghost-btn" data-role="copy-train-log">העתק את כל לוג האימון</button>
      </div>
    </div>`;
}

function trainLogReport(train) {
  const job = train?.job || {};
  const progress = train?.progress || {};
  const score = train?.score || {};
  const log = Array.isArray(progress.log) ? progress.log.filter(Boolean) : [];
  const lines = [
    "לוג אימון ASR",
    `עבודה: ${job.id || progress.job_id || ""}`,
    `מצב: ${job.status || (train?.busy ? "running" : "")}`,
    `צעדים: ${progress.step || 0} מתוך ${progress.total || 0}`,
    progress.loss != null ? `loss אחרון (חלון דיווח): ${Number(progress.loss).toFixed(3)}` : "",
    progress.avg_loss != null ? `ממוצע loss: ${Number(progress.avg_loss).toFixed(3)}` : "",
    "הציון הוא מדידת המודל מול תיקונים ושיחת הבדיקה.",
    train?.active_adapter ? `אדפטר: ${train.active_adapter}` : "",
    job.correction_count ? `תיקונים שמורים: ${job.correction_count}` : "",
    trainingRunShape(log, []).clips != null ? `קליפים שנכנסו לאימון: ${trainingRunShape(log, []).clips}` : "",
    "",
    "לוג מלא",
    ...(log.length ? log : [progress.message || job.progress || "אין שורות לוג."]),
    "",
    "בדיקה מול תיקונים ושיחות",
    score.model_score != null
      ? `${baselineLabel(score)} ${score.old_score} · מודל ${score.model_score} · שיפור ${score.gain} · נמדדו ${score.measured || 0}`
      : score.message || "עוד לא נמדד שיפור.",
    ...runSummaryLines(train),
  ];
  const adapterName = String(train?.active_adapter || "").split("/").pop();
  const scoredName = String(score.adapter || "").split("/").pop();
  if (score.model_score != null && adapterName && scoredName && scoredName !== adapterName) {
    lines.push(`המדידה השמורה שייכת לאדפטר ${scoredName}.`);
  }
  const evalCalls = Array.isArray(train?.eval_calls) ? train.eval_calls : [];
  if (evalCalls.length) lines.push(`שיחות לבדיקה אחרי אימון: ${evalCalls.join(", ")}`);
  const goldCalls = Array.isArray(train?.gold_calls) ? train.gold_calls : score.gold_calls || [];
  if (goldCalls.length) lines.push(`שיחות תקן זהב: ${goldCalls.join(", ")}`);
  if (score.verified) lines.push("הציון נמדד רק מול שיחות שנבדקו ידנית.");
  for (const sample of Array.isArray(score.samples) ? score.samples : []) {
    const mark = sample.eval ? "שיחת בדיקה" : "תיקון";
    lines.push(
      `${mark} ${sample.call_id || ""} · זהב: ${sample.after || ""} · מודל: ${sample.model_text || ""} · ${baselineLabel(score)} ${sample.old_score} ← מודל ${sample.model_score} · שיפור ${sample.gain}`
    );
  }
  const trains = Array.isArray(train?.history?.trains) ? train.history.trains : [];
  if (trains.length) {
    lines.push("", "אימונים קודמים");
    for (const row of trains) {
      lines.push(`${row.t || ""} · ${row.clips || 0} קליפים · ${row.adapter || ""}`);
    }
  }
  const scores = Array.isArray(train?.history?.scores) ? train.history.scores : [];
  if (scores.length) {
    lines.push("", "מדידות מודל");
    for (const row of scores) {
      lines.push(
        `${row.t || ""} · ${row.adapter || ""} · ${baselineLabel(row)} ${row.old_score} · מודל ${row.model_score} · שיפור ${row.gain}${row.rejected ? " · לא הופעל" : ""}`
      );
    }
  }
  return lines.filter((line, index, all) => line !== "" || all[index - 1] !== "").join("\n");
}

async function copyTrainLog(button) {
  if (button) button.disabled = true;
  try {
    const res = await apiFetch("/api/admin/asr/train");
    if (!res.ok) throw new Error(await res.text());
    const train = await res.json();
    const copied = await writeClipboard(trainLogReport(train));
    setCorrectionsMsg(copied ? "לוג האימון הועתק ללוח." : "ההעתקה ללוח נכשלה.");
    if (button) button.textContent = copied ? "הועתק" : "העתק את כל לוג האימון";
  } catch (_) {
    setCorrectionsMsg("העתקת לוג האימון נכשלה.", "error");
    if (button) button.textContent = "העתק את כל לוג האימון";
  } finally {
    if (button) button.disabled = false;
  }
}

function ensureTrainPoll(busy) {
  if (busy && !trainPollTimer) {
    trainPollTimer = setInterval(refreshTrainProgress, 2000);
  }
  if (!busy && trainPollTimer) {
    clearInterval(trainPollTimer);
    trainPollTimer = 0;
  }
}

async function refreshTrainProgress() {
  const statusRes = await apiFetch("/api/admin/asr/train");
  if (!statusRes.ok) return;
  const status = await statusRes.json();
  const panel = document.getElementById("panel-corrections");
  if (panel && !panel.hidden && asrTrainStatus) {
    const current = asrTrainStatus.querySelector(".train-progress");
    const stick = !current || current.querySelector(".train-log")?.scrollTop + current.querySelector(".train-log")?.clientHeight >= current.querySelector(".train-log")?.scrollHeight - 8;
    const markup = renderTrainProgress(status);
    if (current) current.outerHTML = markup;
    else if (markup) asrTrainStatus.insertAdjacentHTML("afterbegin", markup);
    const log = asrTrainStatus.querySelector(".train-log");
    if (stick && log) log.scrollTop = log.scrollHeight;
    const jobLine = asrTrainStatus.querySelector("[data-train-job]");
    const shown = trainStepFromLog(status);
    if (jobLine && shown) {
      jobLine.textContent = `עבודה אחרונה: ${status.job?.status || "running"} · צעד ${shown.step} מתוך ${shown.total} · רץ עכשיו…`;
    }
  }
  if (asrTrainBtn) asrTrainBtn.disabled = !!status.busy;
  if (!status.busy && !status.score_busy) {
    ensureTrainPoll(false);
    await loadCorrections();
  }
}

function renderCorrectionIndicators(stats, train) {
  const host = document.getElementById("correctionIndicators");
  if (!host) return;
  const score = train?.score || null;
  const busy = !!train?.score_busy;
  const samples = Array.isArray(score?.samples) ? score.samples : [];
  const shownSamples = [
    ...samples.filter((sample) => sample.eval),
    ...samples.filter((sample) => !sample.eval),
  ].slice(0, 6);
  const sampleHtml = shownSamples
    .map((sample) => {
      const gainClass = Number(sample.gain) >= 1 ? "gain-up" : Number(sample.gain) <= -1 ? "gain-down" : "";
      return `
        <button type="button" class="score-sample" data-role="open-score-sample" data-id="${escapeHtml(sample.id || "")}" data-call-id="${escapeHtml(sample.call_id || "")}">
          <span class="who" dir="ltr">${escapeHtml(sample.call_id || "")} · ${formatGain(sample.gain)} · עריכה</span>
          <span dir="auto"><span class="correction-tag">זהב</span> ${escapeHtml(sample.after || "")}</span>
          <span dir="auto"><span class="correction-tag">מודל</span> ${escapeHtml(sample.model_text || "")}</span>
          <span class="${gainClass}">${baselineLabel(score)} ${formatScore(sample.old_score)} ← מודל ${formatScore(sample.model_score)}</span>
        </button>`;
    })
    .join("");
  const measuredNote = score?.verified
    ? `נמדדו ${score.measured || 0} קטעים משיחות תקן זהב · ${score.improved || 0} השתפרו${score.wer != null ? ` · שגיאות מילים ${score.wer}% (בסיס ${score.base_wer}%)` : ""}`
    : score?.measured
    ? `נמדדו ${score.measured} קטעים עם תיקון משמעותי · ${score.improved || 0} השתפרו`
    : score?.message || "עוד לא נמדד המודל מול תיקונים משמעותיים.";
  host.innerHTML = `
    ${renderTrainingChart(train?.history)}
    <div class="stats">
      <div class="stat">
        <strong id="unverifiedCallCount">${stats?.unverified_calls ?? 0}</strong>
        <span>שיחות לאישור</span>
      </div>
      <div class="stat">
        <strong>${stats?.unverified_corrections ?? 0}</strong>
        <span>תיקונים פתוחים</span>
      </div>
      <div class="stat">
        <strong>${headlineScore(score, score?.old_score)}</strong>
        <span>${score?.baseline === "base_model" ? "ציון מודל הבסיס" : "התאמת המקור"}</span>
      </div>
      <div class="stat ${scoreClass(score?.gain)}">
        <strong dir="ltr">${headlineScore(score, score?.gain, true)}</strong>
        <span>שיפור המודל · ${headlineScore(score, score?.model_score)}</span>
      </div>
    </div>
    <div class="score-actions">
      <button type="button" class="ghost-btn" data-role="measure-model" ${busy ? "disabled" : ""}>${busy ? "מודד…" : "מדוד שיפור"}</button>
      <p class="score-note">${escapeHtml(measuredNote)}${score?.verified ? ` · ${Array.isArray(score.gold_calls) ? score.gold_calls.length : 0} שיחות שנבדקו ידנית` : ""}${!score?.verified && stats?.significant_corrections ? ` · ${stats.significant_corrections} תיקונים משמעותיים בארכיון` : ""}${Array.isArray(train?.eval_calls) && train.eval_calls.length ? ` · ${train.eval_calls.length} שיחות לבדיקה אחרי אימון` : ""}</p>
    </div>
    ${sampleHtml ? `<div class="score-samples">${sampleHtml}</div>` : ""}`;
}

function paintQueueStats(stats) {
  const calls = document.getElementById("unverifiedCallCount");
  if (calls && stats) calls.textContent = String(stats.unverified_calls ?? 0);
  const open = document.querySelector("#correctionIndicators .stat:nth-child(2) strong");
  if (open && stats) open.textContent = String(stats.unverified_corrections ?? 0);
}

function correctionsListUrl() {
  const include = document.getElementById("showApprovedCorrections")?.checked;
  return include ? "/api/admin/corrections?include_approved=true" : "/api/admin/corrections";
}

async function loadCorrections() {
  const [listRes, trainRes] = await Promise.all([
    apiFetch(correctionsListUrl()),
    apiFetch("/api/admin/asr/train"),
  ]);
  const listData = listRes.ok ? await listRes.json() : { items: [], stats: {} };
  const trainData = trainRes.ok ? await trainRes.json() : {};
  renderCorrections(listData.items || [], listData.stats || trainData.stats || {}, trainData);
}

const correctionStudio = document.getElementById("correctionStudio");
const correctionStudioAudio = document.getElementById("correctionStudioAudio");
const correctionStudioText = document.getElementById("correctionStudioText");
const correctionStudioMsg = document.getElementById("correctionStudioMsg");
if (correctionStudioAudio) {
  correctionStudioAudio.innerHTML = callPlayerMarkup("קליפ התיקון", "", {
    preload: "none",
    deck: "full",
  });
  bindCallPlayers(correctionStudioAudio);
}

function openCorrectionFromRow(row) {
  if (!row || !correctionStudio) return;
  const id = row.id || "";
  const before = (row.before_text || "").trim();
  const after = (row.after_text || "").trim();
  correctionStudio.dataset.id = id;
  const metaEl = document.getElementById("correctionStudioMeta");
  if (metaEl) {
    metaEl.textContent = `${row.call_id || ""} · ${speakerLabel(row.speaker)} · ${Number(row.t0 || 0).toFixed(1)}–${Number(row.t1 || 0).toFixed(1)}s · ${row.status || ""}`;
  }
  if (correctionStudioText) correctionStudioText.value = after;
  const beforePanel = document.getElementById("correctionStudioBefore");
  const beforeBody = document.getElementById("correctionStudioBeforeText");
  if (beforePanel && beforeBody) {
    const show = Boolean(before) && before !== after;
    beforePanel.hidden = !show;
    beforeBody.textContent = before;
    const summary = beforePanel.querySelector("summary");
    if (summary) summary.textContent = `לפני · ${before.length} תווים`;
    beforePanel.open = show && before.length < 280;
  }
  if (correctionStudioMsg) correctionStudioMsg.textContent = "";
  const audio = correctionStudio.querySelector("audio");
  const src = id ? `/api/admin/corrections/${encodeURIComponent(id)}/audio` : "";
  if (audio) {
    audio.preload = "auto";
    if (!src) audio.removeAttribute("src");
    else if (audio.getAttribute("src") !== src) audio.src = src;
    audio.playbackRate = savedPlaybackRate();
    audio.loop = false;
    audio.dispatchEvent(new Event("ratechange"));
  }
  const player = correctionStudio.querySelector(".hlb-player");
  if (player) player.hidden = !src;
  for (const clip of correctionsResults?.querySelectorAll("audio") || []) clip.pause();
  if (!correctionStudio.open) correctionStudio.showModal();
  correctionStudio.querySelector(".hlb-play")?.focus();
}

function openCorrectionStudio(article) {
  if (!article || !correctionStudio) return;
  const id = article.querySelector("[data-role='save-correction']")?.dataset.id || "";
  const field = article.querySelector("textarea");
  const beforeEl = article.querySelector(".correction-before");
  let before = "";
  if (beforeEl) {
    const clone = beforeEl.cloneNode(true);
    clone.querySelector(".correction-tag")?.remove();
    before = clone.textContent.trim();
  }
  const meta = article.querySelector(".correction-meta")?.textContent || "";
  correctionStudio.dataset.id = id;
  const metaEl = document.getElementById("correctionStudioMeta");
  if (metaEl) metaEl.textContent = meta;
  if (correctionStudioText) correctionStudioText.value = field?.value || "";
  const beforePanel = document.getElementById("correctionStudioBefore");
  const beforeBody = document.getElementById("correctionStudioBeforeText");
  if (beforePanel && beforeBody) {
    const after = (field?.value || "").trim();
    const show = Boolean(before.trim()) && before.trim() !== after;
    beforePanel.hidden = !show;
    beforeBody.textContent = before;
    const summary = beforePanel.querySelector("summary");
    if (summary) summary.textContent = `לפני · ${before.length} תווים`;
    beforePanel.open = show && before.length < 280;
  }
  if (correctionStudioMsg) correctionStudioMsg.textContent = "";
  const audio = correctionStudio.querySelector("audio");
  const src = article.querySelector("audio")?.getAttribute("src") || "";
  if (audio) {
    audio.preload = "auto";
    if (!src) audio.removeAttribute("src");
    else if (audio.getAttribute("src") !== src) audio.src = src;
    audio.playbackRate = savedPlaybackRate();
    audio.loop = false;
    audio.dispatchEvent(new Event("ratechange"));
  }
  const player = correctionStudio.querySelector(".hlb-player");
  if (player) player.hidden = !src;
  for (const clip of correctionsResults?.querySelectorAll("audio") || []) clip.pause();
  if (!correctionStudio.open) correctionStudio.showModal();
  correctionStudio.querySelector(".hlb-play")?.focus();
}

async function saveCorrectionText(id, text, approve = false, silence = false) {
  const res = await apiFetch(`/api/admin/corrections/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: silence ? "" : text, approve, silence }),
  });
  if (!res.ok) return null;
  try {
    return await res.json();
  } catch (_) {
    return {};
  }
}

function correctionRowById(correctionId) {
  return (
    correctionsResults?.querySelector(
      `[data-role='save-correction'][data-id='${CSS.escape(correctionId || "")}']`
    )?.closest(".correction-row") || null
  );
}

function neighboringCorrectionRow(card) {
  if (!card) return correctionsResults?.querySelector(".correction-row") || null;
  let next = card.nextElementSibling;
  while (next && !next.classList.contains("correction-row")) next = next.nextElementSibling;
  if (next) return next;
  let prev = card.previousElementSibling;
  while (prev && !prev.classList.contains("correction-row")) prev = prev.previousElementSibling;
  return prev;
}

function clearEmptyCorrectionQueue() {
  if (correctionsResults && !correctionsResults.querySelector(".correction-row")) {
    correctionsResults.innerHTML = `<p class="live-empty">אין שיחות שממתינות לאישור.</p>`;
  }
}

function hideApprovedCall(callId, correctionId) {
  const showing = document.getElementById("showApprovedCorrections")?.checked;
  if (!showing && correctionStudio?.open) correctionStudio.close();
  if (showing) return;
  const rows = callId
    ? correctionsResults?.querySelectorAll(
        `.correction-row[data-call-id='${CSS.escape(callId)}']`
      )
    : correctionsResults?.querySelectorAll(
        `[data-role='save-correction'][data-id='${CSS.escape(correctionId || "")}']`
      );
  rows?.forEach((node) => {
    const card = node.classList.contains("correction-row") ? node : node.closest(".correction-row");
    card?.remove();
  });
  clearEmptyCorrectionQueue();
}

function hideSilencedCorrection(correctionId, { followNext = false } = {}) {
  const showing = document.getElementById("showApprovedCorrections")?.checked;
  const card = correctionRowById(correctionId);
  const next = neighboringCorrectionRow(card);
  if (showing) {
    if (card) {
      const meta = card.querySelector(".correction-meta");
      if (meta) meta.textContent = meta.textContent.replace(/·\s*\S+\s*$/, "· silence");
      const field = card.querySelector("textarea");
      if (field) field.value = "";
      if (!card.querySelector(".correction-quiet")) {
        const note = document.createElement("p");
        note.className = "correction-quiet";
        note.textContent = "שקט — האימון הבא ילמד את הקליפ בלי מילים";
        card.querySelector(".correction-meta")?.after(note);
      }
    }
    if (correctionStudio?.open && followNext && next && next !== card) {
      openCorrectionStudio(next);
      return;
    }
    if (correctionStudio?.open && correctionStudio.dataset.id === correctionId) {
      if (correctionStudioText) correctionStudioText.value = "";
      const metaEl = document.getElementById("correctionStudioMeta");
      if (metaEl) metaEl.textContent = metaEl.textContent.replace(/·\s*\S+\s*$/, "· silence");
    }
    return;
  }
  card?.remove();
  clearEmptyCorrectionQueue();
  if (correctionStudio?.open) {
    if (followNext && next) openCorrectionStudio(next);
    else correctionStudio.close();
  }
}

correctionsResults?.addEventListener("click", async (event) => {
  const openBtn = event.target.closest("[data-role='open-correction']");
  if (openBtn) {
    openCorrectionStudio(openBtn.closest(".correction-row"));
    return;
  }
  const button = event.target.closest(
    "[data-role='save-correction'], [data-role='approve-correction'], [data-role='silence-correction']"
  );
  if (!button || !correctionsResults) return;
  const approve = button.dataset.role === "approve-correction";
  const silence = button.dataset.role === "silence-correction";
  const article = button.closest(".correction-row");
  const field = article?.querySelector("textarea");
  const text = (field?.value || "").trim();
  if (!silence && !text) {
    setCorrectionsMsg("כתוב את הטקסט המתוקן לפני השמירה.", "error");
    return;
  }
  button.disabled = true;
  setCorrectionsMsg(silence ? "מסמן כשקט…" : approve ? "שומר ומעלים…" : "שומר תיקון…");
  const saved = await saveCorrectionText(button.dataset.id || "", text, approve, silence);
  button.disabled = false;
  if (!saved) {
    setCorrectionsMsg("שמירת התיקון נכשלה.", "error");
    return;
  }
  if (saved.stats) paintQueueStats(saved.stats);
  if (silence) {
    const showingApproved = document.getElementById("showApprovedCorrections")?.checked;
    hideSilencedCorrection(button.dataset.id || "", { followNext: false });
    setCorrectionsMsg(
      showingApproved
        ? "הקליפ סומן כשקט. האימון הבא ילמד אותו בלי מילים."
        : "הקליפ סומן כשקט וירד מהרשימה."
    );
    return;
  }
  if (approve) {
    hideApprovedCall(saved.correction?.call_id || article.dataset.callId || "", button.dataset.id || "");
    setCorrectionsMsg("השיחה אושרה וירדה מהרשימה.");
    return;
  }
  setCorrectionsMsg("התיקון נשמר, גם בשיחה.");
});

document.getElementById("showApprovedCorrections")?.addEventListener("change", () => {
  loadCorrections();
});

document.getElementById("correctionIndicators")?.addEventListener("click", async (event) => {
  const sample = event.target.closest("[data-role='open-score-sample']");
  if (sample) {
    const callId = sample.dataset.callId || "";
    const id = sample.dataset.id || "";
    setCorrectionsMsg("פותח את קליפ הזהב…");
    const res = await apiFetch(
      `/api/admin/corrections?include_approved=true&limit=1000&call_id=${encodeURIComponent(callId)}`
    );
    const data = res.ok ? await res.json() : { items: [] };
    const row = (data.items || []).find((item) => item.id === id);
    if (!row) {
      setCorrectionsMsg("קליפ הזהב לא נמצא.", "error");
      return;
    }
    setCorrectionsMsg("");
    openCorrectionFromRow(row);
    return;
  }
  const button = event.target.closest("[data-role='measure-model']");
  if (!button) return;
  button.disabled = true;
  setCorrectionsMsg("מודד את המודל על תיקונים משמעותיים…");
  const res = await apiFetch("/api/admin/asr/score", { method: "POST" });
  if (!res.ok) {
    button.disabled = false;
    const detail = apiDetailText(await res.text(), "המדידה לא התחילה.");
    setCorrectionsMsg(detail, "auto");
    return;
  }
  const poll = setInterval(async () => {
    const statusRes = await apiFetch("/api/admin/asr/train");
    if (!statusRes.ok) return;
    const status = await statusRes.json();
    renderCorrectionIndicators(status.stats || {}, status);
    if (!status.score_busy) {
      clearInterval(poll);
      const gain = status.score?.gain;
      setCorrectionsMsg(
        Number.isFinite(Number(gain))
          ? `המדידה הסתיימה. שיפור המודל: ${headlineScore(status.score, gain, true)}.`
          : status.score?.message || "המדידה הסתיימה."
      );
    }
  }, 2000);
});

correctionStudio?.addEventListener("close", () => {
  correctionStudio.querySelector("audio")?.pause();
});
correctionStudio?.querySelector("[data-role='close-studio']")?.addEventListener("click", () => {
  correctionStudio.close();
});
async function saveStudioCorrection(approve, silence = false) {
  const role = silence ? "silence-studio" : approve ? "approve-studio" : "save-studio";
  const button = correctionStudio?.querySelector(`[data-role='${role}']`);
  const id = correctionStudio?.dataset.id || "";
  const text = (correctionStudioText?.value || "").trim();
  if (!silence && !text) {
    if (correctionStudioMsg) correctionStudioMsg.textContent = "כתוב את הטקסט המתוקן לפני השמירה.";
    return;
  }
  if (button) button.disabled = true;
  if (correctionStudioMsg) {
    correctionStudioMsg.textContent = silence ? "מסמן כשקט…" : approve ? "שומר ומעלים…" : "שומר תיקון…";
  }
  const saved = await saveCorrectionText(id, text, approve, silence);
  if (button) button.disabled = false;
  if (!saved) {
    if (correctionStudioMsg) correctionStudioMsg.textContent = "שמירת התיקון נכשלה.";
    return;
  }
  if (saved.stats) paintQueueStats(saved.stats);
  const card = correctionsResults?.querySelector(
    `[data-role='save-correction'][data-id='${CSS.escape(id)}']`
  );
  const field = card?.closest(".correction-row")?.querySelector("textarea");
  if (field) field.value = silence ? "" : text;
  if (silence) {
    hideSilencedCorrection(id, { followNext: true });
    const note = correctionStudio?.open
      ? "הקליפ סומן כשקט. עוברים לקליפ הבא."
      : "הקליפ סומן כשקט וירד מהרשימה.";
    if (correctionStudioMsg) correctionStudioMsg.textContent = note;
    setCorrectionsMsg(note);
    return;
  }
  if (approve) {
    hideApprovedCall(saved.correction?.call_id || card?.closest(".correction-row")?.dataset.callId || "", id);
    setCorrectionsMsg("השיחה אושרה וירדה מהרשימה.");
    return;
  }
  if (correctionStudioMsg) correctionStudioMsg.textContent = "התיקון נשמר, גם בשיחה.";
  setCorrectionsMsg("התיקון נשמר, גם בשיחה.");
}

correctionStudio?.querySelector("[data-role='save-studio']")?.addEventListener("click", () => {
  saveStudioCorrection(false);
});
correctionStudio?.querySelector("[data-role='silence-studio']")?.addEventListener("click", () => {
  saveStudioCorrection(false, true);
});
correctionStudio?.querySelector("[data-role='approve-studio']")?.addEventListener("click", () => {
  saveStudioCorrection(true);
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (!isAdmin() && btn.hasAttribute("data-admin-only")) return;
    activateTab(btn.dataset.tab || "calls");
  });
});
window.addEventListener("hashchange", () => {
  activateTab(tabFromLocation(), { updateHash: false });
});

function paintServerRestart(data) {
  if (!serverRestartBtn) return;
  const reason = String(data?.reason || "");
  const allowed = !!data?.allowed && !reason;
  serverRestartBtn.disabled = restartWait || !allowed;
  serverRestartBtn.dataset.restartAllowed = allowed ? "1" : "0";
  serverRestartBtn.title = allowed ? "השרת פנוי" : reason;
  if (serverRestartReason) serverRestartReason.textContent = allowed ? "" : reason;
}

async function readApiDetail(res) {
  const data = await res.json().catch(() => null);
  if (data && typeof data.detail === "string" && data.detail) return data.detail;
  if (data && typeof data.reason === "string" && data.reason) return data.reason;
  return "";
}

function paintCallIntake(accepting) {
  if (!callIntakeBtn) return;
  const paused = !accepting;
  callIntakeBtn.textContent = paused ? "קבל שיחות חדשות" : "אל תקבל שיחות חדשות";
  callIntakeBtn.classList.toggle("is-paused", paused);
  callIntakeBtn.setAttribute("aria-pressed", paused ? "true" : "false");
  if (callIntakeStatus) {
    callIntakeStatus.hidden = !paused;
    callIntakeStatus.textContent = paused
      ? "שיחות חדשות לא מתקבלות. שיחה שכבר התחילה ממשיכה עד הסיום."
      : "";
  }
}

async function refreshCallIntake() {
  if (!isAdmin() || !callIntakeBtn) return;
  try {
    const res = await apiFetch("/api/admin/call-intake");
    if (!res.ok) return;
    const data = await res.json();
    paintCallIntake(data.accept_new_calls !== false);
  } catch (_) {
    /* login redirect or the server is restarting */
  }
}

callIntakeBtn?.addEventListener("click", async () => {
  if (!isAdmin() || !callIntakeBtn) return;
  const acceptingNow = callIntakeBtn.getAttribute("aria-pressed") !== "true";
  callIntakeBtn.disabled = true;
  try {
    const res = await apiFetch("/api/admin/call-intake", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ accept_new_calls: !acceptingNow }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (callIntakeStatus) {
        callIntakeStatus.hidden = false;
        callIntakeStatus.textContent =
          res.status === 404
            ? "השרת עוד לא טען את הכפתור. הפעל מחדש כשאין עומס."
            : data.detail || "לא ניתן לעדכן את קבלת השיחות.";
      }
      return;
    }
    paintCallIntake(data.accept_new_calls !== false);
    window.dispatchEvent(new Event("linenote:intake-changed"));
  } catch (_) {
    if (callIntakeStatus) {
      callIntakeStatus.hidden = false;
      callIntakeStatus.textContent = "לא ניתן לעדכן את קבלת השיחות.";
    }
  } finally {
    callIntakeBtn.disabled = false;
  }
});

let restartPollInFlight = false;

async function refreshServerRestart() {
  if (!isAdmin() || restartWait || !serverRestartBtn || restartPollInFlight) return;
  restartPollInFlight = true;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2500);
  try {
    const res = await apiFetch("/api/admin/server/restart", { signal: ctrl.signal });
    if (!res.ok) return;
    paintServerRestart(await res.json());
  } catch (_) {
    /* login redirect, a slow archive check, or a restart already dropping the socket */
  } finally {
    clearTimeout(timer);
    restartPollInFlight = false;
  }
}

async function waitForServerRestart(oldPid) {
  restartWait = true;
  serverRestartBtn.disabled = true;
  if (serverRestartReason) serverRestartReason.textContent = "ממתין שהשרת יחזור…";
  const started = Date.now();
  while (Date.now() - started < 180000) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    try {
      const res = await fetch("/api/admin/server/restart", { credentials: "same-origin" });
      if (!res.ok) continue;
      const data = await res.json();
      if (data?.pid && Number(data.pid) !== Number(oldPid)) {
        location.reload();
        return;
      }
      if (data?.reason) {
        restartWait = false;
        paintServerRestart(data);
        return;
      }
    } catch (_) {
      if (serverRestartReason) serverRestartReason.textContent = "השרת עולה מחדש…";
    }
  }
  restartWait = false;
  if (serverRestartReason) {
    serverRestartReason.textContent = "השרת עוד לא חזר. רענן את הדף בעוד רגע.";
  }
  serverRestartBtn.disabled = false;
}

serverRestartBtn?.addEventListener("click", async () => {
  if (restartWait || serverRestartBtn.disabled) return;
  if (!window.confirm("להפעיל מחדש את השרת עכשיו?")) return;
  let current = null;
  try {
    const statusRes = await apiFetch("/api/admin/server/restart");
    current = statusRes.ok ? await statusRes.json() : null;
  } catch (_) {
    return;
  }
  if (!current?.allowed) {
    paintServerRestart(current || { allowed: false, reason: "שיחה חיה" });
    return;
  }
  serverRestartBtn.disabled = true;
  if (serverRestartReason) serverRestartReason.textContent = "מפעיל מחדש…";
  const res = await apiFetch("/api/admin/server/restart", { method: "POST" });
  if (res.status === 409) {
    const detail = await readApiDetail(res);
    paintServerRestart({ allowed: false, reason: detail || "לא פנוי" });
    return;
  }
  if (!res.ok) {
    serverRestartBtn.disabled = false;
    if (serverRestartReason) serverRestartReason.textContent = "ההפעלה מחדש נכשלה.";
    return;
  }
  await waitForServerRestart(current.pid);
});

document.addEventListener("click", (event) => {
  const button = event.target?.closest?.("[data-role='open-call']");
  if (!button) return;
  event.preventDefault();
  openCallDetail(button.dataset.openCall);
});

asrTrainStatus?.addEventListener("click", (event) => {
  if (event.target?.closest?.("[data-role='open-review-from-loss']")) {
    openReviewWizard();
    return;
  }
  const button = event.target?.closest?.("[data-role='copy-train-log']");
  if (!button) return;
  event.preventDefault();
  copyTrainLog(button);
});

asrTrainBtn?.addEventListener("click", async () => {
  setCorrectionsMsg("מתחיל אימון LoRA…");
  asrTrainBtn.disabled = true;
  const res = await apiFetch("/api/admin/asr/train", { method: "POST" });
  const detail = apiDetailText(await res.text(), "אימון נדחה.");
  if (!res.ok) {
    setCorrectionsMsg(detail, "auto");
    await loadCorrections();
    return;
  }
  setCorrectionsMsg("אימון רץ ברקע. רענון אוטומטי בעוד רגע.");
  const poll = setInterval(async () => {
    await loadCorrections();
    const statusRes = await apiFetch("/api/admin/asr/train");
    if (!statusRes.ok) return;
    const status = await statusRes.json();
    if (!status.busy) {
      clearInterval(poll);
      setCorrectionsMsg(
        status.job?.status === "done"
          ? "האימון הסתיים והאדפטר פעיל."
          : status.job?.error || "האימון הסתיים.",
        status.job?.status === "done" ? "info" : "error"
      );
    }
  }, 4000);
});

asrAdapterClearBtn?.addEventListener("click", async () => {
  const res = await apiFetch("/api/admin/asr/adapter/clear", { method: "POST" });
  setCorrectionsMsg(res.ok ? "חזרה למודל הבסיס." : "לא ניתן לנקות אדפטר.", res.ok ? "info" : "error");
  await loadCorrections();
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
document.getElementById("callsSort")?.addEventListener("change", () => {
  searchCalls(document.getElementById("callsSearch"));
});
document.getElementById("customersSearch").addEventListener("submit", (e) => {
  e.preventDefault();
  searchCustomers(e.target);
});

callsResults?.addEventListener("click", (e) => {
  const dayToggle = e.target.closest("[data-day-toggle]");
  if (dayToggle) {
    e.preventDefault();
    toggleCallsDayGroup(dayToggle);
    return;
  }
  const card = e.target.closest("[data-call-id]");
  if (!card) return;
  openCallDetail(card.dataset.callId);
});
callsResults?.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  if (e.target.closest("[data-day-toggle]")) return;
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

let summarizeAllTimer = null;

function renderSummarizeAllProgress(data) {
  const el = document.getElementById("summarizeAllStatus");
  if (!el || !data) return;
  if (data.running) {
    const already = data.skipped_existing ? ` · דילוג קיימים ${data.skipped_existing}` : "";
    el.textContent = `מסכם עם Qwen… ${data.done || 0}/${data.total || 0} · נכשלו ${data.failed || 0} · דולגו ${data.skipped || 0}${already}${data.current ? ` · ${data.current}` : ""}`;
    return;
  }
  if (data.total || data.skipped_existing) {
    const already = data.skipped_existing ? `, ${data.skipped_existing} כבר היה סיכום` : "";
    el.textContent = `הסתיים: ${data.done || 0} סוכמו, ${data.skipped || 0} דולגו, ${data.failed || 0} נכשלו${already}${data.error ? ` · ${data.error}` : ""}`;
  }
}

function startSummarizeAllPolling() {
  if (summarizeAllTimer) return;
  summarizeAllTimer = setInterval(async () => {
    const res = await apiFetch("/api/admin/calls/summarize-all/progress");
    if (!res.ok) return;
    const data = await res.json();
    renderSummarizeAllProgress(data);
    if (!data.running) {
      clearInterval(summarizeAllTimer);
      summarizeAllTimer = null;
      await searchCalls(document.getElementById("callsSearch"));
    }
  }, 1500);
}

document.getElementById("summarizeAllBtn")?.addEventListener("click", async () => {
  const onlyMissing = document.getElementById("summarizeOnlyMissing")?.checked !== false;
  const res = await apiFetch("/api/admin/calls/summarize-all", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ only_missing: onlyMissing }),
  });
  const detail = await res.text();
  if (!res.ok) {
    const el = document.getElementById("summarizeAllStatus");
    if (el) el.textContent = detail.slice(0, 220) || "סיכום מרוכז נכשל — בדוק OPENROUTER_API_KEY / GEMINI_API_KEY.";
    return;
  }
  const data = JSON.parse(detail);
  renderSummarizeAllProgress(data.summarize || data);
  startSummarizeAllPolling();
});

function hideContactSuggestion() {
  if (contactSuggestBox) contactSuggestBox.hidden = true;
  if (contactSuggestStatus) contactSuggestStatus.textContent = "";
}

function fillContactSuggestion(payload) {
  if (!contactSuggestBox) return;
  const needed = Boolean(payload?.needed);
  contactSuggestBox.hidden = !needed && !payload?.name && !payload?.company;
  if (contactSuggestLead) {
    const bits = [];
    if (payload?.current_name) bits.push(`עכשיו: ${payload.current_name}`);
    if (payload?.tika_found) bits.push("נמצא בטיקה");
    else if (payload?.phone) bits.push("טיקה לא מזהה את המספר");
    bits.push(payload?.tika_writable ? "אפשר ליצור את איש הקשר בטיקה" : "טיקה מאפשרת שאילתה לפי טלפון");
    contactSuggestLead.textContent = bits.join(" · ");
  }
  if (contactNameInput) contactNameInput.value = payload?.name || "";
  if (contactCompanyInput) contactCompanyInput.value = payload?.company || "";
  if (contactCustomerInput) contactCustomerInput.value = payload?.customer || "";
  if (contactPhoneInput) contactPhoneInput.value = payload?.phone || "";
  if (contactNotesInput) contactNotesInput.value = payload?.notes || "";
  fillTikaCustomers(payload?.tika_customers || [], payload?.tika_customer_id);
  if (contactSuggestStatus) {
    contactSuggestStatus.textContent = needed
      ? "בדקו את הפרטים ואשרו שמירה. הרשומה המקומית מתעדכנת, ואם נבחר לקוח בטיקה גם איש הקשר שם."
      : "";
  }
}

function tikaCustomerLabel(row) {
  return [row?.hebrew_name, row?.name, row?.english_name]
    .map((part) => String(part || "").trim())
    .filter(Boolean)
    .filter((part, index, all) => all.indexOf(part) === index)
    .join(" · ");
}

function fillTikaCustomers(rows, selectedId) {
  if (!contactTikaCustomer || !contactTikaCustomerLabel) return;
  const customers = Array.isArray(rows) ? rows : [];
  contactTikaCustomer.innerHTML = "";
  if (!customers.length) {
    contactTikaCustomerLabel.hidden = true;
    return;
  }
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = customers.length > 1 ? "בחרו לקוח בטיקה" : "";
  if (customers.length > 1) contactTikaCustomer.append(blank);
  customers.forEach((row) => {
    const option = document.createElement("option");
    option.value = String(row.id ?? "");
    option.textContent = tikaCustomerLabel(row) || String(row.id ?? "");
    contactTikaCustomer.append(option);
  });
  const wanted = selectedId != null ? String(selectedId) : customers.length === 1 ? String(customers[0].id ?? "") : "";
  if (wanted) contactTikaCustomer.value = wanted;
  contactTikaCustomerLabel.hidden = false;
}

async function loadContactSuggestion(callId) {
  if (!callId || !contactSuggestBox) return;
  const token = ++contactSuggestToken;
  contactSuggestBox.hidden = false;
  if (contactSuggestLead) contactSuggestLead.textContent = "מחלץ איש קשר מהשיחה…";
  if (contactSuggestStatus) contactSuggestStatus.textContent = "";
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(callId)}/contact-suggestion`
    );
    const detail = await res.text();
    if (!res.ok) throw new Error(detail || `HTTP ${res.status}`);
    if (token !== contactSuggestToken || activeCallDetailId !== callId) return;
    fillContactSuggestion(JSON.parse(detail));
  } catch (err) {
    if (token !== contactSuggestToken) return;
    if (contactSuggestLead) {
      contactSuggestLead.textContent =
        err?.message?.slice?.(0, 180) || "לא ניתן לחלץ איש קשר מהשיחה.";
    }
  }
}

async function saveSuggestedContact() {
  if (!activeCallDetailId) return;
  const name = String(contactNameInput?.value || "").trim();
  const phone = String(contactPhoneInput?.value || "").trim();
  if (!name && !phone) {
    if (contactSuggestStatus) contactSuggestStatus.textContent = "צריך שם או טלפון.";
    return;
  }
  if (contactSaveBtn) contactSaveBtn.disabled = true;
  if (saveContactBtn) saveContactBtn.disabled = true;
  if (contactSuggestStatus) contactSuggestStatus.textContent = "שומר איש קשר…";
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/contact`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          company: String(contactCompanyInput?.value || "").trim(),
          customer: String(contactCustomerInput?.value || "").trim(),
          phone,
          notes: String(contactNotesInput?.value || "").trim(),
          tika_customer_id: contactTikaCustomer?.value
            ? Number(contactTikaCustomer.value)
            : null,
        }),
      }
    );
    const detail = await res.text();
    if (!res.ok) throw new Error(detail || `HTTP ${res.status}`);
    const payload = JSON.parse(detail);
    const stored = payload.call && typeof payload.call === "object" ? payload.call : null;
    if (stored && activeCallDetail) {
      const segments = Array.isArray(stored.segments) ? stored.segments : [];
      renderCallDetail(
        {
          ...activeCallDetail,
          ...stored,
          segments: segments.length ? segments : activeCallDetail.segments || [],
        },
        activeCallDetailId,
        { reloadContact: false }
      );
      const card = callsResults?.querySelector(
        `[data-call-id="${CSS.escape(activeCallDetailId)}"]`
      );
      if (card) {
        card.outerHTML = renderCallCard({
          ...activeCallDetail,
          ...stored,
          consistency: stored.consistency ?? activeCallDetail.consistency,
          asr_confidence: stored.asr_confidence ?? activeCallDetail.asr_confidence,
        });
      }
    }
    const who = [payload.customer?.name, payload.customer?.company]
      .map((part) => String(part || "").trim())
      .filter(Boolean)
      .join(" · ");
    const tika = payload.tika || {};
    const tikaNote =
      tika.action === "created"
        ? "נוצר איש קשר בטיקה."
        : tika.action === "updated"
          ? "איש הקשר בטיקה עודכן."
          : tika.action === "linked"
            ? "טיקה קישרה את המספר."
            : tika.reason === "needs_customer"
              ? "נשמר מקומית. בחרו לקוח בטיקה כדי ליצור שם את איש הקשר."
              : tika.reason === "no_customer"
                ? "נשמר מקומית. אין בטיקה לקוח בשם הזה."
                : "נשמר מקומית. טיקה לא עודכנה.";
    if (tika.reason === "needs_customer") fillTikaCustomers(tika.customers || []);
    if (contactSuggestStatus) {
      contactSuggestStatus.textContent = who ? `נשמר: ${who}. ${tikaNote}` : tikaNote;
    }
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = who
        ? `איש הקשר נשמר: ${who}`
        : "איש הקשר נשמר.";
    }
  } catch (err) {
    if (contactSuggestStatus) {
      contactSuggestStatus.textContent =
        err?.message?.slice?.(0, 180) || "שמירת איש הקשר נכשלה.";
    }
  } finally {
    if (contactSaveBtn) contactSaveBtn.disabled = false;
    if (saveContactBtn && activeCallDetail) {
      saveContactBtn.disabled = !externalPhone(activeCallDetail);
    }
  }
}

saveContactBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  if (contactSuggestBox) {
    contactSuggestBox.hidden = false;
    contactNameInput?.focus();
  }
});

contactSaveBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  saveSuggestedContact();
});

tikaContactBtn?.addEventListener("click", async (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  if (!activeCallDetailId || !tikaContactBtn) return;
  tikaContactBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "שואל את טיקה על איש הקשר…";
  }
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/tika-contact`,
      { method: "POST" }
    );
    const detail = await res.text();
    if (!res.ok) throw new Error(detail || `HTTP ${res.status}`);
    const payload = JSON.parse(detail);
    const stored = payload.call && typeof payload.call === "object" ? payload.call : null;
    if (stored && activeCallDetail) {
      const segments = Array.isArray(stored.segments) ? stored.segments : [];
      renderCallDetail(
        {
          ...activeCallDetail,
          ...stored,
          segments: segments.length ? segments : activeCallDetail.segments || [],
        },
        activeCallDetailId
      );
      const card = callsResults?.querySelector(
        `[data-call-id="${CSS.escape(activeCallDetailId)}"]`
      );
      if (card) {
        card.outerHTML = renderCallCard({
          ...activeCallDetail,
          ...stored,
          consistency: stored.consistency ?? activeCallDetail.consistency,
          asr_confidence: stored.asr_confidence ?? activeCallDetail.asr_confidence,
        });
      }
    }
    if (callDetailRetranscribeStatus) {
      if (payload.ok) {
        const who = [payload.customer_name, payload.customer_company]
          .map((part) => String(part || "").trim())
          .filter(Boolean)
          .join(" · ");
        callDetailRetranscribeStatus.textContent = who
          ? `נמצא בטיקה: ${who}`
          : "איש הקשר מטיקה נקשר לשיחה.";
      } else if (payload.reason === "not_found") {
        callDetailRetranscribeStatus.textContent = payload.phone
          ? `לא נמצא איש קשר בטיקה למספר ${payload.phone}`
          : "לא נמצא איש קשר בטיקה.";
      } else if (payload.reason === "no_phone") {
        callDetailRetranscribeStatus.textContent = "אין מספר חיצוני לשאילתה.";
      } else {
        callDetailRetranscribeStatus.textContent = "שאילתת טיקה נכשלה.";
      }
    }
  } catch (err) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent =
        err?.message?.slice?.(0, 180) || "שאילתת טיקה נכשלה.";
    }
  } finally {
    if (tikaContactBtn && activeCallDetail) {
      const phone = externalPhone(activeCallDetail);
      tikaContactBtn.disabled = !phone;
    } else if (tikaContactBtn) {
      tikaContactBtn.disabled = false;
    }
  }
});

summarizeCallBtn?.addEventListener("click", async (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  if (!activeCallDetailId || !summarizeCallBtn) return;
  summarizeCallBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "מסכם עם Qwen4 (OpenRouter)…";
  }
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/summarize?force=true`,
      { method: "POST" }
    );
    const detail = await res.text();
    if (!res.ok) throw new Error(detail || `HTTP ${res.status}`);
    const payload = JSON.parse(detail);
    if (activeCallDetail) {
      activeCallDetail.summary = payload.summary || "";
      if (payload.subject) activeCallDetail.subject = payload.subject;
      if (payload.tika) activeCallDetail.tika = payload.tika;
      renderCallDetail(activeCallDetail, activeCallDetailId);
    }
    if (callDetailRetranscribeStatus) {
      const tika = payload.tika || {};
      const linked = Array.isArray(tika.open_tickets) ? tika.open_tickets : [];
      const closed = tikaCollectTickets(tika).filter(tikaTicketIsClosed);
      const tikaNote = tika.linked
        ? ` · Tika קריאה #${linked[0]?.id ?? "?"}`
        : closed.length
          ? ` · Tika קריאה סגורה #${closed[0]?.id ?? "?"}`
          : tika.id != null
            ? " · נשלח ל-Tika"
            : "";
      if (payload.skipped) {
        callDetailRetranscribeStatus.textContent = `כבר יש סיכום לשיחה.${tikaNote}`;
      } else if (payload.provider === "fallback") {
        callDetailRetranscribeStatus.textContent =
          "לא התקבל סיכום מודל — נשמר סיכום אוטומטי קצר. בדקו OPENROUTER_API_KEY / GEMINI_API_KEY ב-.env והפעילו מחדש את השרת.";
      } else {
        const model = payload.model ? ` · ${payload.model}` : "";
        const label =
          payload.provider === "openrouter"
            ? "Qwen"
            : payload.provider === "gemini"
              ? "Gemini"
              : payload.provider || "LLM";
        callDetailRetranscribeStatus.textContent = `סיכום ${label} נשמר (${payload.provider || ""}${model}).${tikaNote}`;
      }
    }
  } catch (err) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent =
        err?.message?.slice?.(0, 180) ||
        "סיכום נכשל — בדוק OPENROUTER_API_KEY / GEMINI_API_KEY.";
    }
  } finally {
    summarizeCallBtn.disabled = false;
  }
});

function paintGoldStandard(info) {
  if (!goldStandardBtn) return;
  const marked = !!info?.gold;
  const blocked = !marked && info?.gold_blocked ? String(info.gold_blocked) : "";
  goldStandardBtn.disabled = !activeCallDetailId;
  goldStandardBtn.setAttribute("aria-pressed", marked ? "true" : "false");
  // Stays clickable so the reason can be read on touch screens too.
  goldStandardBtn.dataset.blocked = blocked;
  goldStandardBtn.setAttribute("aria-disabled", blocked ? "true" : "false");
  goldStandardBtn.title = blocked || "התמלול המתוקן נשמר. אימון חדש לא ידרוס אותו ויימדד מולו.";
  goldStandardBtn.textContent = marked ? "תקן זהב" : blocked ? "תקן זהב חסום (שימשה לאימון)" : "סמן כתקן זהב";
}

function paintTrainEval(info) {
  if (!trainEvalBtn) return;
  if (!info && activeCallDetailId) {
    refreshTrainEval();
    return;
  }
  const enabled = !!info?.enabled;
  const score = info?.full_score ?? info?.before_score;
  trainEvalBtn.disabled = !activeCallDetailId;
  trainEvalBtn.setAttribute("aria-pressed", enabled ? "true" : "false");
  trainEvalBtn.textContent = enabled ? "בבדיקה אחרי אימון" : "לבדיקה אחרי אימון";
  const count = Number(info?.corrections || 0);
  trainEvalBtn.title = count
    ? `לפני התיקון: ${formatScore(score)} מתוך 100 · תורים שתוקנו ${formatScore(info?.before_score)} · ${count} תיקונים`
    : "אין תיקונים בשיחה הזו עדיין";
  paintGoldStandard(info);
  if (callDetailRetranscribeStatus && count && !callDetailRetranscribeStatus.textContent) {
    callDetailRetranscribeStatus.textContent =
      `בנצ׳מרק לפני התיקון: ${formatScore(score)} · תורים שתוקנו ${formatScore(info?.before_score)} · ${count} תיקונים`;
  }
}

async function refreshTrainEval() {
  if (!activeCallDetailId) return;
  const callId = activeCallDetailId;
  try {
    const res = await apiFetch(`/api/admin/calls/${encodeURIComponent(callId)}/train-eval`);
    if (!res.ok || activeCallDetailId !== callId) return;
    const info = await res.json();
    if (activeCallDetail) activeCallDetail.train_eval = info;
    paintTrainEval(info);
  } catch (_) {
    /* the button stays available for the next open */
  }
}

async function toggleTrainEval() {
  if (!activeCallDetailId || !trainEvalBtn) return;
  const enabled = trainEvalBtn.getAttribute("aria-pressed") !== "true";
  trainEvalBtn.disabled = true;
  try {
    const res = await apiFetch(
      `/api/admin/calls/${encodeURIComponent(activeCallDetailId)}/train-eval`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const info = await res.json();
    if (activeCallDetail) activeCallDetail.train_eval = info;
    paintTrainEval(info);
    if (callDetailRetranscribeStatus) {
      const score = info.full_score ?? info.before_score;
      callDetailRetranscribeStatus.textContent = info.enabled
        ? `השיחה תיבדק אחרי האימון. בנצ׳מרק לפני התיקון: ${formatScore(score)}`
        : "השיחה הוסרה מהבדיקה שאחרי האימון.";
    }
  } catch (_) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "שמירת הבדיקה נכשלה.";
    }
  } finally {
    trainEvalBtn.disabled = false;
  }
}

contextMarksBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  markActiveCallContext();
});
weakSentencesBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  weakSentencesFirst = !weakSentencesFirst;
  weakSentencesBtn.setAttribute("aria-pressed", weakSentencesFirst ? "true" : "false");
  if (activeCallDetail) renderCallDetail(activeCallDetail, activeCallDetailId);
});
trainEvalBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  toggleTrainEval();
});

async function toggleGoldStandard() {
  if (!activeCallDetailId || !goldStandardBtn) return;
  const enabled = goldStandardBtn.getAttribute("aria-pressed") !== "true";
  if (enabled && goldStandardBtn.dataset.blocked) {
    if (callDetailRetranscribeStatus) callDetailRetranscribeStatus.textContent = goldStandardBtn.dataset.blocked;
    return;
  }
  goldStandardBtn.disabled = true;
  try {
    const res = await apiFetch(
      `/api/admin/calls/${encodeURIComponent(activeCallDetailId)}/gold`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const info = await res.json();
    if (activeCallDetail) activeCallDetail.train_eval = info;
    paintTrainEval(info);
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = info.gold
        ? "השיחה נשמרה כתקן זהב. תמלול מחדש לא ידרוס אותה, והציון יימדד מולה."
        : "השיחה הוסרה מתקן הזהב.";
    }
  } catch (err) {
    if (callDetailRetranscribeStatus) {
      const detail = apiDetailText(err?.message);
      callDetailRetranscribeStatus.textContent = /[א-ת]/.test(detail) ? detail : "שמירת תקן הזהב נכשלה.";
    }
  } finally {
    goldStandardBtn.disabled = !activeCallDetailId;
  }
}

goldStandardBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  toggleGoldStandard();
});
compareElevenBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  compareActiveCallWithEleven();
});
function shareUrlFor(call) {
  const fromApi = (call?.share_url || "").trim();
  if (fromApi.startsWith("http")) return fromApi;
  const shareUuid = (call?.share_uuid || "").trim();
  if (shareUuid.length < 16) return "";
  return `${PUBLIC_SHARE_ORIGIN}/calls/${shareUuid}`;
}

function renderShareLink(call) {
  const url = shareUrlFor(call);
  const ready = url.length > 0;
  if (shareCallBtn) {
    shareCallBtn.disabled = !ready;
    shareCallBtn.title = ready ? url : "אין עדיין מזהה שיתוף לשיחה";
  }
  if (!shareLinkRow || !shareLink) return;
  shareLinkRow.hidden = !ready;
  shareLink.href = url;
  shareLink.textContent = url;
  if (copyShareBtn) {
    copyShareBtn.textContent = "העתק";
    copyShareBtn.classList.remove("copied");
    copyShareBtn.disabled = !ready;
  }
}

async function writeClipboard(text) {
  if (navigator.clipboard?.writeText && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      /* http:// on the LAN has no clipboard permission */
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.insetInlineStart = "-9999px";
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (_) {
    ok = false;
  }
  area.remove();
  return ok;
}

let shareCopiedTimer = 0;

async function copyActiveShareLink() {
  const url = shareUrlFor(activeCallDetail);
  if (!url) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "אין מזהה שיתוף לשיחה זו.";
    }
    return;
  }
  const copied = await writeClipboard(url);
  if (copyShareBtn) {
    copyShareBtn.textContent = copied ? "✓" : "העתק";
    copyShareBtn.classList.toggle("copied", copied);
    window.clearTimeout(shareCopiedTimer);
    if (copied) {
      shareCopiedTimer = window.setTimeout(() => {
        if (!copyShareBtn) return;
        copyShareBtn.textContent = "העתק";
        copyShareBtn.classList.remove("copied");
      }, 2000);
    }
  }
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = copied
      ? "הקישור הועתק."
      : "לא ניתן להעתיק — סמן את הקישור ידנית.";
  }
}

speakerFocusBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  const next = !speakerFocusEnabled();
  setSpeakerFocusEnabled(next);
  if (turnPlayAudio) stopTurnPlayback();
});

shareCallBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  copyActiveShareLink();
});
copyShareBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  copyActiveShareLink();
});

exportTranscriptBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  const existing = document.getElementById("exportTranscriptMenu");
  if (existing) {
    existing.remove();
    return;
  }
  const menu = document.createElement("div");
  menu.id = "exportTranscriptMenu";
  menu.className = "export-transcript-menu";
  menu.innerHTML = `
    <button type="button" data-export="txt">TXT · דוברים</button>
    <button type="button" data-export="srt">SRT · כתוביות</button>
    <button type="button" data-export="json">JSON · מובנה</button>`;
  exportTranscriptBtn.parentElement?.appendChild(menu);
  const close = (event) => {
    if (event && menu.contains(event.target)) return;
    menu.remove();
    document.removeEventListener("click", close, true);
  };
  menu.addEventListener("click", (event) => {
    const btn = event.target.closest?.("[data-export]");
    if (!btn) return;
    event.preventDefault();
    event.stopPropagation();
    downloadTranscriptExport(btn.dataset.export || "txt");
    menu.remove();
    document.removeEventListener("click", close, true);
  });
  setTimeout(() => document.addEventListener("click", close, true), 0);
});

callDetailDeltas?.addEventListener("click", async (e) => {
  const btn = e.target.closest?.("[data-choice]");
  if (!btn || !activeCallDetailId) return;
  e.preventDefault();
  e.stopPropagation();
  const card = btn.closest("[data-delta-index]");
  const index = Number(card?.dataset?.deltaIndex);
  const delta = activeDeltas[index];
  if (!delta) return;
  const choice = btn.dataset.choice;
  const customText = card.querySelector('[data-role="custom"]')?.value || "";
  if (choice === "custom" && !customText.trim()) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "כתוב את התיקון הידני לפני השמירה.";
    }
    return;
  }
  btn.disabled = true;
  try {
    const res = await apiFetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/deltas/resolve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          choice,
          ours: delta.ours || "",
          theirs: delta.theirs || "",
          t0: delta.t0,
          t1: delta.t1,
          speaker: delta.speaker || "agent",
          custom_text: customText,
        }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const result = await res.json();
    card?.classList.add("resolved");
    delta.status = "resolved";
    delta.custom = customText.trim();
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent =
        choice === "custom"
          ? "נשמר תיקון ידני לאימון."
          : choice === "theirs"
            ? "נשמר תיקון מ-ElevenLabs לאימון."
            : "נשמר אישור לגרסה המקומית לאימון.";
    }
    if (result.segments) {
      renderCallDetail(
        {
          ...activeCallDetail,
          text: result.text,
          final_text: result.text,
          transcript: result.text,
          segments: result.segments || [],
          speakers: result.speakers || [],
          audio: result.audio || activeCallDetail?.audio || {},
          status: "ended",
        },
        activeCallDetailId
      );
      // Keep deltas panel visible after transcript refresh.
      renderDeltas({ deltas: activeDeltas });
    }
  } catch (err) {
    btn.disabled = false;
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "שמירת בחירת הפער נכשלה.";
    }
  }
});

document.getElementById("customerCreate")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());
  const res = await apiFetch("/api/admin/customers", {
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
  const res = await apiFetch(`/api/admin/customers/${encodeURIComponent(id)}`, {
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
  const res = await apiFetch("/api/admin/lexicon", {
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
    const res = await apiFetch(`/api/admin/lexicon/${encodeURIComponent(id)}`, {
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
  const res = await apiFetch(`/api/admin/lexicon/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (lexiconMsg) {
    lexiconMsg.textContent = res.ok ? "המונח הוסר." : "מחיקה נכשלה.";
  }
  if (res.ok) await loadLexicon();
});

async function loadExtensionAliases() {
  const box = document.getElementById("extensionAliasResults");
  if (!box || !isAdmin()) return;
  const res = await apiFetch("/api/admin/extensions");
  if (!res.ok) {
    box.innerHTML = `<p class="live-empty">לא ניתן לטעון כינויי שלוחות.</p>`;
    return;
  }
  const data = await res.json();
  const items = data.items || [];
  box.innerHTML = items.length
    ? items
        .map(
          (row) => `
      <article class="card user-card" data-extension="${escapeHtml(row.extension)}">
        <div>
          <strong dir="auto">שלוחה ${escapeHtml(row.extension)}</strong>
          <div class="open-hint">${escapeHtml(row.display_name || "")}</div>
        </div>
        <div class="user-actions">
          <button type="button" class="ghost-btn" data-ext-delete>מחק</button>
        </div>
      </article>`
        )
        .join("")
    : `<p class="live-empty">עדיין אין כינויים — הוסף למשל 202 → אליזבת.</p>`;
}

document.getElementById("extensionAliasForm")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!isAdmin()) return;
  const form = ev.target;
  const body = Object.fromEntries(new FormData(form).entries());
  const msg = document.getElementById("extensionAliasMsg");
  if (msg) msg.textContent = "שומר…";
  const res = await apiFetch("/api/admin/extensions", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      extension: String(body.extension || "").trim(),
      display_name: String(body.display_name || "").trim(),
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (msg) msg.textContent = data.detail || "שמירה נכשלה.";
    return;
  }
  form.reset();
  if (msg) msg.textContent = "הכינוי נשמר.";
  await loadExtensionAliases();
  const callsForm = document.getElementById("callsSearch");
  if (callsForm) searchCalls(callsForm);
});

document.getElementById("extensionAliasResults")?.addEventListener("click", async (ev) => {
  const btn = ev.target.closest?.("[data-ext-delete]");
  const card = ev.target.closest?.("[data-extension]");
  if (!btn || !card || !isAdmin()) return;
  const extension = card.dataset.extension;
  const msg = document.getElementById("extensionAliasMsg");
  const res = await apiFetch(`/api/admin/extensions/${encodeURIComponent(extension)}`, {
    method: "DELETE",
  });
  if (msg) msg.textContent = res.ok ? "נמחק." : "מחיקה נכשלה.";
  if (res.ok) {
    await loadExtensionAliases();
    const callsForm = document.getElementById("callsSearch");
    if (callsForm) searchCalls(callsForm);
  }
});

let storageMigrateTimer = null;

function formatBytes(n) {
  const v = Number(n) || 0;
  if (v < 1024) return `${v} B`;
  if (v < 1024 ** 2) return `${(v / 1024).toFixed(1)} KB`;
  if (v < 1024 ** 3) return `${(v / 1024 ** 2).toFixed(1)} MB`;
  return `${(v / 1024 ** 3).toFixed(2)} GB`;
}

async function loadStorage() {
  if (!isAdmin()) return;
  const status = document.getElementById("storageStatus");
  const targetsBox = document.getElementById("storageTargets");
  const volumesBox = document.getElementById("storageVolumes");
  const msg = document.getElementById("storageMsg");
  const res = await apiFetch("/api/admin/storage");
  if (!res.ok) {
    if (msg) msg.textContent = "טעינת אחסון נכשלה.";
    return;
  }
  const data = await res.json();
  if (status) {
    status.innerHTML = `
      <div>Staging מקומי: <code dir="ltr">${escapeHtml(data.staging_path || "")}</code></div>
      <div>תיקיות שיחה ב-staging: ${escapeHtml(String(data.staging_calls ?? 0))} · ${escapeHtml(formatBytes(data.staging_bytes))}</div>
      <div>ברירת מחדל לארכיון: <code dir="ltr">${escapeHtml(data.default_root || "")}</code></div>
    `;
  }
  const targets = data.targets || [];
  if (targetsBox) {
    targetsBox.innerHTML = targets.length
      ? targets
          .map((t) => {
            const def = t.is_default ? " · ברירת מחדל" : "";
            const ok = t.writable ? "כתוב" : t.exists ? "קריאה בלבד" : "לא זמין";
            return `
        <article class="card user-card" data-storage-id="${escapeHtml(t.id || "")}">
          <div>
            <strong dir="auto">${escapeHtml(t.name || "")}${def}</strong>
            <div class="open-hint" dir="ltr">${escapeHtml(t.kind || "")} · ${escapeHtml(t.mount_path || "")}</div>
            <div class="open-hint">${escapeHtml(ok)}${t.share_url ? ` · ${escapeHtml(t.share_url)}` : ""}</div>
          </div>
          <div class="user-actions">
            ${
              t.is_default
                ? ""
                : `<button type="button" class="ghost-btn" data-storage-default>הגדר כברירת מחדל</button>
                   <button type="button" class="ghost-btn" data-storage-delete>הסר</button>`
            }
          </div>
        </article>`;
          })
          .join("")
      : `<p class="live-empty">אין יעדים רשומים.</p>`;
  }
  const volumes = data.volumes || [];
  if (volumesBox) {
    volumesBox.innerHTML = volumes.length
      ? volumes
          .map((v) => {
            const registered = targets.some((t) => t.mount_path === v.path);
            return `
        <article class="card user-card" data-volume-path="${escapeHtml(v.path || "")}">
          <div>
            <strong dir="auto">${escapeHtml(v.name || "")}</strong>
            <div class="open-hint" dir="ltr">${escapeHtml(v.path || "")}</div>
            <div class="open-hint">${v.writable ? "כתוב" : "לא ניתן לכתיבה"}</div>
          </div>
          <div class="user-actions">
            ${
              registered
                ? `<span class="open-hint">כבר רשום</span>`
                : `<button type="button" class="ghost-btn admin-write" data-volume-add>הוסף כיעד</button>
                   <button type="button" class="primary-btn admin-write" data-volume-default>ברירת מחדל</button>`
            }
          </div>
        </article>`;
          })
          .join("")
      : `<p class="live-empty">לא נמצאו Volumes.</p>`;
  }
  renderMigrateProgress(data.migrate);
  if (data.migrate?.running) startStorageMigratePolling();
}

async function setStorageDefault(targetId) {
  const msg = document.getElementById("storageMsg");
  const res = await apiFetch("/api/admin/storage/default", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_id: targetId }),
  });
  const data = await res.json().catch(() => ({}));
  if (msg) msg.textContent = res.ok ? "ברירת המחדל עודכנה." : data.detail || "עדכון נכשל.";
  if (res.ok) await loadStorage();
}

async function registerVolumePath(mountPath, makeDefault) {
  const msg = document.getElementById("storageMsg");
  const name = String(mountPath || "").split("/").filter(Boolean).pop() || mountPath;
  const res = await apiFetch("/api/admin/storage/targets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      kind: "volume",
      mount_path: mountPath,
      make_default: !!makeDefault,
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (msg) {
    msg.textContent = res.ok ? "היעד נרשם." : data.detail || "רישום נכשל.";
  }
  if (res.ok) await loadStorage();
}

function renderMigrateProgress(p) {
  const box = document.getElementById("storageMigrateProgress");
  const status = document.getElementById("storageMigrateStatus");
  const count = document.getElementById("storageMigrateCount");
  const bar = document.getElementById("storageMigrateBar");
  const fill = document.getElementById("storageMigrateFill");
  const title = document.getElementById("storageMigrateTitle");
  const btn = document.getElementById("storageMigrateBtn");
  if (!box || !status) return;
  const done = Number(p?.done || 0);
  const failed = Number(p?.failed || 0);
  const total = Number(p?.total || 0);
  const finished = done + failed;
  const running = !!p?.running;
  const show = running || finished > 0 || !!p?.error;
  box.hidden = !show;
  if (btn) btn.disabled = running;
  if (!show) {
    status.textContent = "";
    return;
  }
  const percent = total > 0 ? Math.min(100, Math.round((finished / total) * 100)) : running ? 0 : finished ? 100 : 0;
  if (count) count.textContent = total > 0 ? `${finished} / ${total}` : running ? "סופר שיחות…" : `${finished}`;
  if (title) title.textContent = running ? "מעביר שיחות לאחסון המרוחק" : p?.error ? "ההעברה נעצרה" : "ההעברה הסתיימה";
  if (bar) {
    bar.setAttribute("aria-valuenow", String(percent));
    bar.setAttribute("aria-valuetext", total > 0 ? `${finished} מתוך ${total}` : `${percent}%`);
  }
  if (fill) fill.style.width = `${percent}%`;
  if (running) {
    status.textContent = total
      ? `${percent}% · הועברו ${done}${failed ? ` · נכשלו ${failed}` : ""}${p.current ? ` · עכשיו ${p.current}` : ""}`
      : "מכין את רשימת השיחות להעברה…";
    return;
  }
  if (p?.error) {
    status.textContent = `ההעברה נכשלה: ${p.error}`;
    return;
  }
  status.textContent = `הועברו ${done}, נכשלו ${failed}, מתוך ${total || finished}.`;
}

function startStorageMigratePolling() {
  if (storageMigrateTimer) return;
  storageMigrateTimer = setInterval(async () => {
    const res = await apiFetch("/api/admin/storage/migrate/progress");
    if (!res.ok) return;
    const p = await res.json();
    renderMigrateProgress(p);
    if (!p.running) {
      clearInterval(storageMigrateTimer);
      storageMigrateTimer = null;
      await loadStorage();
    }
  }, 1200);
}

document.getElementById("refreshStorageBtn")?.addEventListener("click", () => {
  if (isAdmin()) loadStorage();
});

document.getElementById("storageTargets")?.addEventListener("click", async (ev) => {
  if (!isAdmin()) return;
  const card = ev.target.closest?.("[data-storage-id]");
  if (!card) return;
  const id = card.dataset.storageId;
  if (ev.target.closest?.("[data-storage-default]")) {
    await setStorageDefault(id);
    return;
  }
  if (ev.target.closest?.("[data-storage-delete]")) {
    const msg = document.getElementById("storageMsg");
    const res = await apiFetch(`/api/admin/storage/targets/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
    const data = await res.json().catch(() => ({}));
    if (msg) msg.textContent = res.ok ? "היעד הוסר." : data.detail || "הסרה נכשלה.";
    if (res.ok) await loadStorage();
  }
});

document.getElementById("storageVolumes")?.addEventListener("click", async (ev) => {
  if (!isAdmin()) return;
  const card = ev.target.closest?.("[data-volume-path]");
  if (!card) return;
  const mountPath = card.dataset.volumePath;
  if (ev.target.closest?.("[data-volume-default]")) {
    await registerVolumePath(mountPath, true);
    return;
  }
  if (ev.target.closest?.("[data-volume-add]")) {
    await registerVolumePath(mountPath, false);
  }
});

document.getElementById("storageSmbForm")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!isAdmin()) return;
  const form = ev.target;
  const fd = new FormData(form);
  const msg = document.getElementById("storageMsg");
  if (msg) msg.textContent = "מחבר SMB…";
  const res = await apiFetch("/api/admin/storage/mount/smb", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      host: String(fd.get("host") || "").trim(),
      share: String(fd.get("share") || "").trim(),
      username: String(fd.get("username") || "").trim(),
      password: String(fd.get("password") || ""),
      mount_name: String(fd.get("mount_name") || "").trim(),
      make_default: fd.get("make_default") === "on",
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (msg) msg.textContent = res.ok ? "SMB חובר ונרשם." : data.detail || "חיבור SMB נכשל.";
  if (res.ok) {
    form.reset();
    await loadStorage();
  }
});

document.getElementById("storageNfsForm")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!isAdmin()) return;
  const form = ev.target;
  const fd = new FormData(form);
  const msg = document.getElementById("storageMsg");
  if (msg) msg.textContent = "מחבר NFS…";
  const res = await apiFetch("/api/admin/storage/mount/nfs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      server_path: String(fd.get("server_path") || "").trim(),
      mount_name: String(fd.get("mount_name") || "").trim(),
      make_default: fd.get("make_default") === "on",
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (msg) msg.textContent = res.ok ? "NFS חובר ונרשם." : data.detail || "חיבור NFS נכשל.";
  if (res.ok) {
    form.reset();
    await loadStorage();
  }
});

document.getElementById("storageMigrateBtn")?.addEventListener("click", async () => {
  if (!isAdmin()) return;
  const msg = document.getElementById("storageMsg");
  const btn = document.getElementById("storageMigrateBtn");
  if (btn) btn.disabled = true;
  renderMigrateProgress({ running: true, done: 0, failed: 0, total: 0, current: "" });
  const res = await apiFetch("/api/admin/storage/migrate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (btn) btn.disabled = false;
    renderMigrateProgress(null);
    if (msg) msg.textContent = data.detail || "התחלת העברה נכשלה.";
    return;
  }
  if (msg) msg.textContent = "העברה התחילה…";
  renderMigrateProgress(data.migrate || { running: true, done: 0, failed: 0, total: 0 });
  startStorageMigratePolling();
});

async function loadUsers() {
  if (!isAdmin() || !usersResults) return;
  const res = await apiFetch("/api/admin/users");
  if (!res.ok) {
    usersResults.innerHTML = `<p class="live-empty">לא ניתן לטעון משתמשים.</p>`;
    return;
  }
  const data = await res.json();
  const items = data.items || [];
  usersResults.innerHTML = items.length
    ? items
        .map((u) => {
          const roleHe = u.role === "admin" ? "ניהול" : "קריאה";
          const active = u.is_active ? "פעיל" : "מושבת";
          const otherRole = u.role === "admin" ? "read" : "admin";
          const otherRoleHe = otherRole === "admin" ? "ניהול" : "קריאה";
          return `
        <article class="card user-card" data-user-id="${escapeHtml(u.id)}">
          <div>
            <strong dir="auto">${escapeHtml(u.username)}</strong>
            <div class="open-hint">${roleHe} · ${active}</div>
          </div>
          <div class="user-actions">
            <button type="button" class="ghost-btn" data-user-role="${otherRole}">הפוך ל${otherRoleHe}</button>
            <button type="button" class="ghost-btn" data-user-active="${u.is_active ? "0" : "1"}">${
              u.is_active ? "השבת" : "הפעל"
            }</button>
          </div>
        </article>`;
        })
        .join("")
    : `<p class="live-empty">אין משתמשים.</p>`;
}

async function ensureSession() {
  const res = await fetch("/api/auth/me", { credentials: "same-origin" });
  const data = await res.json().catch(() => ({}));
  if (!data?.authenticated || !data.user) {
    goLogin();
    return false;
  }
  state.user = data.user;
  applyRoleUi();
  return true;
}

logoutBtn?.addEventListener("click", async () => {
  stopSessionKeepAlive();
  adminLiveAuthFailed = true;
  if (adminLiveReconnectTimer) {
    clearTimeout(adminLiveReconnectTimer);
    adminLiveReconnectTimer = null;
  }
  try {
    adminLiveWs?.close();
  } catch (_) {}
  try {
    await fetch("/api/auth/logout", {
      method: "POST",
      credentials: "same-origin",
    });
  } catch (_) {
    /* still leave */
  }
  goLogin();
});

userCreateForm?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!isAdmin()) return;
  const body = Object.fromEntries(new FormData(userCreateForm).entries());
  if (usersMsg) usersMsg.textContent = "יוצר…";
  const res = await apiFetch("/api/admin/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      username: String(body.username || "").trim(),
      password: String(body.password || ""),
      role: String(body.role || "read"),
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (usersMsg) usersMsg.textContent = data.detail || "יצירה נכשלה.";
    return;
  }
  userCreateForm.reset();
  if (usersMsg) usersMsg.textContent = "המשתמש נוסף.";
  await loadUsers();
});

usersResults?.addEventListener("click", async (ev) => {
  const card = ev.target.closest("[data-user-id]");
  if (!card || !isAdmin()) return;
  const id = card.dataset.userId;
  const roleBtn = ev.target.closest("[data-user-role]");
  const activeBtn = ev.target.closest("[data-user-active]");
  if (!roleBtn && !activeBtn) return;
  const payload = roleBtn
    ? { role: roleBtn.dataset.userRole }
    : { is_active: activeBtn.dataset.userActive === "1" };
  const res = await apiFetch(`/api/admin/users/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (usersMsg) {
    usersMsg.textContent = res.ok ? "עודכן." : "עדכון נכשל.";
  }
  if (res.ok) await loadUsers();
});

if (await ensureSession()) {
  startSessionKeepAlive({ onSessionExpired: goLogin });
  await loadSettings();
  await loadDashboard();
  await searchCalls(document.getElementById("callsSearch"));
  await searchCustomers(document.getElementById("customersSearch"));
  await loadLexicon();
  await loadCorrections();
  if (isAdmin()) {
    await loadUsers();
    await loadExtensionAliases();
    await refreshServerRestart();
    setInterval(refreshServerRestart, 4000);
    await refreshCallIntake();
    setInterval(refreshCallIntake, 4000);
  }
  // Live PBX events → update "כל השיחות" without a manual refresh.
  connectAdminLiveWs();

  // Seed a couple brand defaults if lexicon empty.
  if (isAdmin()) {
    try {
      const seedRes = await apiFetch("/api/admin/lexicon");
      const seedData = await seedRes.json();
      if ((seedData.count || 0) === 0) {
        for (const term of ["טרוט שלום", "טרוט", "כל המועצה"]) {
          await apiFetch("/api/admin/lexicon", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              term,
              kind: term.includes(" ") ? "phrase" : "brand",
            }),
          });
        }
        await loadLexicon();
      }
    } catch (_) {
      /* ignore seed errors */
    }
  }
}

const reviewWizard = document.getElementById("reviewWizard");
const reviewWizardBody = document.getElementById("reviewWizardBody");
const reviewWizardFoot = document.getElementById("reviewWizardFoot");
const reviewWizardMsg = document.getElementById("reviewWizardMsg");
const reviewWizardSteps = document.getElementById("reviewWizardSteps");
const reviewState = {
  stage: "start",
  clips: [],
  ignored: [],
  index: 0,
  meta: {},
  busy: false,
};

const REVIEW_KIND_LABELS = {
  gold: "ציון נמוך בתקן זהב",
  training: "loss גבוה באימון",
  mismatch: "חשד לטקסט עודף",
  leftover: "שארית של תיקון אוטומטי",
  held: "ממתין לאישור לפני אימון",
  long: "קליפ ארוך",
  short: "קליפ קצר",
  quality: "בדיקת איכות לפני אימון",
};

function wizardMessage(text, kind = "") {
  if (!reviewWizardMsg) return;
  reviewWizardMsg.textContent = text || "";
  reviewWizardMsg.dataset.kind = kind;
}

function wizardStepMarks() {
  reviewWizardSteps?.querySelectorAll("li").forEach((item) => {
    const active = item.dataset.step === reviewState.stage;
    item.classList.toggle("is-active", active);
    if (active) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function wizardCounts() {
  const clips = reviewState.clips;
  const checked = clips.filter((clip) => clip.review === "checked").length;
  const skipped = clips.filter((clip) => clip.review === "skipped").length;
  const ignored = clips.filter((clip) => clip.review === "ignored").length;
  const handled = checked + skipped + ignored;
  return { checked, skipped, ignored, handled, pending: clips.length - handled, total: clips.length };
}

function wizardCallLine(clip) {
  const parts = [];
  if (clip.started_at) parts.push(formatDateTime(clip.started_at));
  if (clip.extension) parts.push(`שלוחה ${clip.extension}`);
  if (clip.source_phone) parts.push(clip.source_phone);
  parts.push(`${Number(clip.t0 || 0).toFixed(1)}–${Number(clip.t1 || 0).toFixed(1)}s`);
  if (clip.gold) parts.push("תקן זהב");
  return parts.join(" · ");
}

function wizardReviewLabel(status) {
  if (status === "checked") return "נבדק";
  if (status === "skipped") return "דולג";
  if (status === "ignored") return "לא ניתן להבנה";
  return "ממתין";
}

function renderWizardStart() {
  const counts = wizardCounts();
  const kinds = {};
  for (const clip of reviewState.clips) {
    for (const kind of clip.kinds || []) kinds[kind] = (kinds[kind] || 0) + 1;
  }
  const kindHtml = Object.entries(kinds)
    .map(
      ([kind, count]) =>
        `<li><strong>${count}</strong> ${escapeHtml(REVIEW_KIND_LABELS[kind] || kind)}</li>`
    )
    .join("");
  const queueItem = (clip, index, role) => {
      const tags = (clip.kinds || [])
        .map((kind) => `<span class="review-tag">${escapeHtml(REVIEW_KIND_LABELS[kind] || kind)}</span>`)
        .join("");
      return `
        <button type="button" class="review-queue-item is-${escapeHtml(clip.review)}" data-role="${role}" data-index="${index}">
          <span class="review-queue-top">
            <span dir="ltr">${index + 1}. ${escapeHtml(clip.call_id)}</span>
            <span class="review-state">${wizardReviewLabel(clip.review)}</span>
          </span>
          <span class="review-queue-where">${escapeHtml(wizardCallLine(clip))}</span>
          <span dir="auto">${escapeHtml(clip.after_text || "(שקט)")}</span>
          <span class="review-tags">${tags}</span>
        </button>`;
  };
  const list = reviewState.clips.map((clip, index) => queueItem(clip, index, "wizard-jump")).join("");
  const ignoredList = reviewState.ignored.map((clip, index) => queueItem(clip, index, "wizard-jump-ignored")).join("");
  const score = reviewState.meta.model_score;
  reviewWizardBody.innerHTML = `
    <p class="review-intro">
      האשף בוחר את הקליפים שהכי משפיעים על הדיוק: קודם קליפי אימון שנשארו עם loss גבוה או שיש בהם חשד לטקסט עודף,
      ואחריהם קליפים של תקן הזהב שהמודל עדיין טועה בהם, קליפים שסוננו או סומנו בבדיקת האיכות, קליפים ארוכים מ־30 שניות וקליפים קצרים משנייה.
    </p>
    ${reviewState.meta.remaining ? `<p class="review-intro">עוד ${Number(reviewState.meta.remaining)} קליפי אימון ממתינים לבדיקה ויופיעו בסבב הבא.</p>` : ""}
    <div class="review-summary">
      <div><strong>${counts.total}</strong><span>קליפים לבדיקה</span></div>
      <div><strong>${counts.pending}</strong><span>ממתינים</span></div>
      <div><strong>${counts.checked}</strong><span>נבדקו</span></div>
      <div><strong>${score == null ? "—" : Number(score).toFixed(1)}</strong><span>ציון המודל הנוכחי</span></div>
    </div>
    ${kindHtml ? `<ul class="review-kinds">${kindHtml}</ul>` : ""}
    <ol class="review-howto">
      <li>השמע את הקליפ.</li>
      <li>השווה את מה שנשמע לטקסט הזהב ולמה שהמודל כתב.</li>
      <li>לחץ «אופציה זו מדויקת» ליד הטקסט הנכון. אם צריך, תקן קודם את טקסט הזהב כך שיכיל רק את המילים שנשמעות בקליפ.</li>
      <li>אם אי אפשר להבין מה נאמר, לחץ «לא ניתן להבנה». הקליפ לא ייכנס לאימון ולמדידה.</li>
    </ol>
    ${list ? `<div class="review-queue">${list}</div>` : reviewState.loadFailed ? "" : `<p class="live-empty">אין כרגע קליפים שדורשים בדיקה.</p>`}
    ${ignoredList ? `<details class="review-ignored"><summary>קליפים שסומנו «לא ניתן להבנה» (${reviewState.ignored.length})</summary><div class="review-queue">${ignoredList}</div></details>` : ""}
  `;
  reviewWizardFoot.innerHTML = `
    <button type="button" class="ghost-btn" data-role="wizard-close">סגור</button>
    <button type="button" class="primary-btn" data-role="wizard-begin" ${counts.total && !reviewState.loadFailed ? "" : "disabled"}>
      ${counts.pending ? "התחל בדיקה" : "עבור לסיכום"}
    </button>
  `;
}

function wizardChoiceButton(role, source) {
  return `<button type="button" class="review-choice" data-role="${role}" aria-label="אופציה זו מדויקת: ${source}" title="שמור ועבור לקליפ הבא">✓ אופציה זו מדויקת</button>`;
}

// Score reports cut model text at 90 characters. Never save a cut text as gold.
function wizardModelTextCut(clip) {
  if (typeof clip.model_text_cut === "boolean") return clip.model_text_cut;
  const text = String(clip.model_text || "");
  return [...text].length === 90 && text.endsWith("…");
}

function renderWizardClip() {
  const clip = reviewState.clips[reviewState.index];
  if (!clip) {
    reviewState.stage = "done";
    renderWizard();
    return;
  }
  const counts = wizardCounts();
  const audio = clip.has_audio
    ? callPlayerMarkup(
        "השמע את הקליפ",
        `/api/admin/corrections/${encodeURIComponent(clip.id)}/audio`,
        { preload: "none", deck: "slim" }
      )
    : `<p class="live-empty">אין קובץ שמע לקליפ הזה.</p>`;
  const reasons = (clip.reasons || [])
    .map((reason) => `<li>${escapeHtml(reason)}</li>`)
    .join("");
  const modelText = String(clip.model_text || "").trim();
  const modelAction = wizardModelTextCut(clip)
    ? `<span class="review-option-hint">הטקסט של המודל נשמר חלקית, ולכן אי אפשר לבחור בו.</span>`
    : wizardChoiceButton("wizard-model", "מה שהמודל כתב");
  const model = modelText
    ? `<section class="review-option" aria-labelledby="reviewModelLabel">
        <div class="review-option-head">
          <span id="reviewModelLabel" class="review-option-label">המודל כתב</span>
          ${clip.model_score == null ? "" : `<span class="review-score">ציון ${Number(clip.model_score).toFixed(0)}</span>`}
        </div>
        <p class="review-option-text" dir="auto">${escapeHtml(modelText)}</p>
        <div class="review-option-foot">${modelAction}</div>
      </section>`
    : "";
  const before = (clip.before_text || "").trim();
  const beforeLine =
    before && before !== (clip.after_text || "").trim()
      ? `<div class="review-compare" dir="auto"><span class="correction-tag">לפני</span> ${escapeHtml(before)}</div>`
      : "";
  const tip =
    (clip.kinds || []).includes("long")
      ? "קליפ ארוך: פתח את השיחה ופצל את הטקסט לתורים קצרים שתואמים לשמע."
      : (clip.kinds || []).includes("short")
        ? "קליפ קצר: ודא שהשמע כולל את המילה המלאה, ושהטקסט הוא בדיוק מה שנאמר."
        : "כתוב בטקסט הזהב רק את מה שנשמע בתוך הקליפ. מילים מהתור שלפני או אחרי מורידות את הציון.";
  reviewWizardBody.innerHTML = `
    <div class="review-progress">
      <span>קליפ ${reviewState.index + 1} מתוך ${counts.total}</span>
      <span>נבדקו ${counts.checked} · דולגו ${counts.skipped}${counts.ignored ? ` · לא ניתן להבנה ${counts.ignored}` : ""} · נשארו ${counts.pending}</span>
    </div>
    <progress class="review-bar" max="${Math.max(1, counts.total)}" value="${counts.handled}"></progress>
    <div class="review-clip-head">
      <strong dir="ltr">${escapeHtml(clip.call_id)}</strong>
      <span>${escapeHtml(wizardCallLine(clip))}</span>
      <span class="review-state">${wizardReviewLabel(clip.review)}</span>
    </div>
    ${reasons ? `<ul class="review-reasons">${reasons}</ul>` : ""}
    ${audio}
    ${beforeLine}
    ${model}
    <section class="review-option review-edit" aria-labelledby="reviewGoldLabel">
      <div class="review-option-head">
        <label id="reviewGoldLabel" class="review-option-label" for="reviewWizardText">טקסט הזהב</label>
        <span class="review-option-hint">אפשר לערוך</span>
      </div>
      <textarea id="reviewWizardText" dir="auto" rows="${Math.min(10, Math.max(2, Math.ceil(String(clip.after_text || "").length / 55)))}" placeholder="${clip.status === "silence" ? "(שקט)" : ""}">${escapeHtml(clip.status === "silence" ? "" : clip.after_text || "")}</textarea>
      <div class="review-option-foot">${wizardChoiceButton("wizard-save", "טקסט הזהב")}</div>
    </section>
    <p class="review-tip">${escapeHtml(clip.review === "ignored" ? "הקליפ הזה לא נכנס לאימון ולמדידה. כדי להחזיר אותו, בחר את הטקסט הנכון או בטל את הסימון." : tip)}</p>
  `;
  bindCallPlayers(reviewWizardBody);
  reviewWizardFoot.innerHTML = `
    <button type="button" class="ghost-btn" data-role="wizard-prev" ${reviewState.index === 0 ? "disabled" : ""}>הקודם</button>
    <button type="button" class="ghost-btn" data-role="wizard-call">פתח את השיחה</button>
    <button type="button" class="ghost-btn" data-role="wizard-silence">שקט</button>
    ${clip.review === "ignored"
      ? `<button type="button" class="ghost-btn" data-role="wizard-restore">בטל סימון</button>`
      : `<button type="button" class="ghost-btn" data-role="wizard-ignore" title="הוצא את הקליפ מהאימון ומהמדידה">לא ניתן להבנה</button>
    <button type="button" class="ghost-btn" data-role="wizard-skip">דלג</button>`}
  `;
}

function renderWizardDone() {
  const counts = wizardCounts();
  const changed = reviewState.clips.filter((clip) => clip.changed).length;
  reviewWizardBody.innerHTML = `
    <div class="review-summary">
      <div><strong>${counts.checked}</strong><span>קליפים נבדקו</span></div>
      <div><strong>${changed}</strong><span>טקסטים שונו</span></div>
      <div><strong>${counts.skipped}</strong><span>דולגו</span></div>
      <div><strong>${counts.pending}</strong><span>עדיין ממתינים</span></div>
    </div>
    ${counts.ignored ? `<p class="review-intro">קליפים שסומנו «לא ניתן להבנה»: ${counts.ignored}. הם לא ייכנסו לאימון ולמדידה.</p>` : ""}
    <ol class="review-howto">
      <li>אם שינית טקסטים או סימנת קליפים «לא ניתן להבנה», לחץ על «שפר מודל» כדי לאמן שוב.</li>
      <li>בסיום האימון המודל נמדד מול שיחות תקן הזהב.</li>
      <li>אפשר להריץ שוב את האשף ולראות אילו קליפים עדיין חלשים.</li>
    </ol>
    ${counts.pending ? `<p>נשארו ${counts.pending} קליפים שלא נבדקו. אפשר לחזור אליהם מהרשימה.</p>` : "<p>כל הקליפים שנבחרו עברו בדיקה.</p>"}
  `;
  reviewWizardFoot.innerHTML = `
    <button type="button" class="ghost-btn" data-role="wizard-list">חזרה לרשימה</button>
    ${reviewState.meta.remaining && counts.handled ? `<button type="button" class="ghost-btn" data-role="wizard-more">טען קליפים נוספים</button>` : ""}
    ${counts.pending ? `<button type="button" class="ghost-btn" data-role="wizard-begin">המשך בדיקה</button>` : ""}
    <button type="button" class="ghost-btn" data-role="wizard-measure">מדוד שיפור</button>
    <button type="button" class="primary-btn" data-role="wizard-train">שפר מודל</button>
  `;
}

function renderWizard() {
  wizardStepMarks();
  if (reviewState.stage === "review") renderWizardClip();
  else if (reviewState.stage === "done") renderWizardDone();
  else renderWizardStart();
}

async function loadReviewWizard() {
  wizardMessage("טוען את הקליפים לבדיקה…");
  const res = await apiFetch("/api/admin/asr/review-wizard");
  if (!res.ok) {
    reviewState.loadFailed = true;
    reviewState.clips = [];
    reviewState.ignored = [];
    wizardMessage(
      res.status === 404
        ? "האשף ייטען אחרי הפעלה מחדש של השרת, כשאין שיחה חיה."
        : "טעינת הקליפים נכשלה.",
      "error"
    );
    return false;
  }
  const data = await res.json();
  const changed = new Map(reviewState.clips.filter((clip) => clip.changed).map((clip) => [clip.id, true]));
  reviewState.clips = (data.clips || []).map((clip) => ({ ...clip, changed: changed.has(clip.id) }));
  reviewState.ignored = data.ignored_clips || [];
  reviewState.meta = data;
  reviewState.loadFailed = false;
  wizardMessage("");
  return true;
}

async function openReviewWizard() {
  if (!reviewWizard) return;
  reviewState.stage = "start";
  reviewState.index = 0;
  if (!reviewWizard.open) reviewWizard.showModal();
  reviewWizardBody.innerHTML = `<p class="live-empty">טוען…</p>`;
  reviewWizardFoot.innerHTML = "";
  await loadReviewWizard();
  renderWizard();
}

function firstPendingIndex(from = 0) {
  const clips = reviewState.clips;
  for (let i = from; i < clips.length; i += 1) {
    if (clips[i].review === "pending") return i;
  }
  for (let i = 0; i < from; i += 1) {
    if (clips[i].review === "pending") return i;
  }
  return -1;
}

async function markReview(clip, status) {
  const res = await apiFetch(`/api/admin/asr/review-wizard/${encodeURIComponent(clip.id)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (!res.ok) {
    // A server started before this option existed rejects the status.
    if (status === "ignored" && res.status === 400 && !("ignored_clips" in reviewState.meta)) {
      throw new Error("האפשרות «לא ניתן להבנה» תפעל אחרי הפעלה מחדש של השרת, כשאין שיחה חיה.");
    }
    throw new Error(await res.text());
  }
  clip.review = status;
}

async function saveWizardText(clip, { silence = false, text: chosen } = {}) {
  const field = document.getElementById("reviewWizardText");
  const text = chosen ?? (field ? field.value : clip.after_text || "");
  const wasSilent = clip.status === "silence";
  if (!silence && !text.trim()) {
    if (wasSilent) return false;
    throw new Error("טקסט הזהב ריק. כתוב את מה שנשמע, או לחץ «שקט».");
  }
  const unchanged = !silence && text.trim() === String(clip.after_text || "").trim() && !wasSilent;
  if (unchanged) return false;
  const res = await apiFetch(`/api/admin/corrections/${encodeURIComponent(clip.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, silence }),
  });
  if (!res.ok) {
    let detail = "שמירת התיקון נכשלה.";
    try {
      const payload = await res.json();
      detail = apiDetailText(payload.detail, detail);
    } catch (_) {
      /* keep default */
    }
    throw new Error(detail);
  }
  clip.after_text = silence ? "" : text.trim();
  if (silence) clip.status = "silence";
  else if (wasSilent) clip.status = "applied";
  clip.changed = true;
  return true;
}

function advanceWizard() {
  const next = firstPendingIndex(reviewState.index + 1);
  if (next < 0) {
    reviewState.stage = "done";
  } else {
    reviewState.index = next;
  }
  renderWizard();
}

async function wizardAction(role, target) {
  if (reviewState.busy) return;
  if (role === "wizard-close") {
    reviewWizard?.close();
    return;
  }
  if (role === "wizard-more") {
    reviewState.busy = true;
    target.disabled = true;
    try {
      if (await loadReviewWizard()) {
        reviewState.stage = "start";
        reviewState.index = 0;
        renderWizard();
      } else {
        target.disabled = false;
      }
    } catch (_) {
      wizardMessage("טעינת הקליפים נכשלה.", "error");
      target.disabled = false;
    } finally {
      reviewState.busy = false;
    }
    return;
  }
  if (role === "wizard-list") {
    reviewState.stage = "start";
    wizardMessage("");
    renderWizard();
    return;
  }
  if (role === "wizard-jump") {
    reviewState.index = Number(target.dataset.index || 0);
    reviewState.stage = "review";
    wizardMessage("");
    renderWizard();
    return;
  }
  if (role === "wizard-jump-ignored") {
    const [clip] = reviewState.ignored.splice(Number(target.dataset.index || 0), 1);
    if (!clip) return;
    reviewState.index = reviewState.clips.push(clip) - 1;
    reviewState.stage = "review";
    wizardMessage("");
    renderWizard();
    return;
  }
  if (role === "wizard-begin") {
    const next = firstPendingIndex(0);
    if (next < 0) reviewState.stage = "done";
    else {
      reviewState.index = next;
      reviewState.stage = "review";
    }
    wizardMessage("");
    renderWizard();
    return;
  }
  if (role === "wizard-prev") {
    reviewState.index = Math.max(0, reviewState.index - 1);
    wizardMessage("");
    renderWizard();
    return;
  }
  if (role === "wizard-measure") {
    reviewWizard?.close();
    document.querySelector("[data-role='measure-model']")?.click();
    return;
  }
  if (role === "wizard-train") {
    reviewWizard?.close();
    if (asrTrainBtn && !asrTrainBtn.disabled) asrTrainBtn.click();
    else setCorrectionsMsg("האימון לא זמין כרגע.");
    return;
  }

  const clip = reviewState.clips[reviewState.index];
  if (!clip) return;
  if (role === "wizard-call") {
    reviewWizard?.close();
    await openCallDetail(clip.call_id);
    return;
  }

  const actions = () =>
    reviewWizard?.querySelectorAll("#reviewWizardFoot button, #reviewWizardBody .review-choice") || [];
  reviewState.busy = true;
  actions().forEach((button) => {
    button.disabled = true;
  });
  try {
    if (role === "wizard-skip") {
      await markReview(clip, "skipped");
      wizardMessage("הקליפ דולג.");
    } else if (role === "wizard-ignore") {
      await markReview(clip, "ignored");
      wizardMessage("הקליפ סומן «לא ניתן להבנה» ולא ייכנס לאימון ולמדידה.");
    } else if (role === "wizard-restore") {
      await markReview(clip, "pending");
      wizardMessage("הסימון בוטל. הקליפ חזר לשימוש וממתין לבדיקה.");
      renderWizard();
      return;
    } else if (role === "wizard-model") {
      const text = String(clip.model_text || "").trim();
      if (!text || wizardModelTextCut(clip)) throw new Error("אי אפשר לבחור בטקסט של המודל בקליפ הזה.");
      wizardMessage("שומר…");
      await saveWizardText(clip, { text });
      await markReview(clip, "checked");
      wizardMessage("הטקסט של המודל נשמר כטקסט הזהב.");
    } else if (role === "wizard-save" || role === "wizard-silence") {
      const silence = role === "wizard-silence";
      wizardMessage("שומר…");
      const changed = await saveWizardText(clip, { silence });
      await markReview(clip, "checked");
      wizardMessage(silence ? "הקליפ סומן כשקט." : changed ? "התיקון נשמר." : "טקסט הזהב אושר.");
    } else {
      return;
    }
    advanceWizard();
  } catch (err) {
    wizardMessage(err?.message || "הפעולה נכשלה.", "error");
  } finally {
    reviewState.busy = false;
    actions().forEach((button) => {
      if (button.dataset.role === "wizard-prev") button.disabled = reviewState.index === 0;
      else button.disabled = false;
    });
  }
}

document.getElementById("asrReviewWizardBtn")?.addEventListener("click", () => {
  openReviewWizard();
});

reviewWizard?.addEventListener("click", (event) => {
  const target = event.target.closest("[data-role]");
  if (!target) return;
  const role = target.dataset.role || "";
  if (!role.startsWith("wizard-")) return;
  event.preventDefault();
  wizardAction(role, target);
});

reviewWizard?.addEventListener("close", () => {
  reviewWizardBody?.querySelectorAll("audio").forEach((audio) => audio.pause());
  loadCorrections().catch(() => {});
});

const asrCandidates = document.getElementById("asrCandidates");
asrCandidates?.addEventListener("toggle", async () => {
  const body = document.getElementById("asrCandidatesBody");
  if (!asrCandidates.open || asrCandidates.dataset.loading) return;
  asrCandidates.dataset.loading = "1";
  if (!body.innerHTML) body.innerHTML = `<p class="loss-axis-note">מחפש שיחות מתאימות…</p>`;
  try {
    const res = await apiFetch("/api/admin/asr/candidates");
    if (!res.ok) throw new Error(res.status === 404 ? "הרשימה תהיה זמינה אחרי הפעלה מחדש של השרת." : "טעינת השיחות נכשלה. סגור ופתח שוב כדי לנסות.");
    const calls = (await res.json()).calls || [];
    body.innerHTML = calls.length
      ? `<p class="loss-axis-note">שיחות אחרונות שעדיין לא תוקנו, משלוחות שונות. פתח שיחה ותקן את הקטעים המוצעים, או אשר אותם אם הם נכונים.</p>` +
        calls.map((call) => `
        <article class="asr-candidate">
          <div class="advice-call-line">
            <p><strong>${escapeHtml(formatDateTime(call.started_at))}</strong> · ${escapeHtml(call.agent || `שלוחה ${call.extension}`)} · <bdi>${escapeHtml(call.phone)}</bdi> · ${Math.max(1, Math.round(call.seconds / 60))} דק׳</p>
            ${openCallButton(call.call_id)}
          </div>
          <ul>${call.turns.map((t) => `<li><span class="asr-candidate-meta"><bdi>${Math.floor(t.t0 / 60)}:${String(Math.floor(t.t0 % 60)).padStart(2, "0")}</bdi> · ${escapeHtml(speakerLabel(t.speaker))} · ${escapeHtml(t.reason)}</span><span dir="auto">${escapeHtml(t.text)}</span></li>`).join("")}</ul>
        </article>`).join("")
      : `<p class="loss-axis-note">לא נמצאו כרגע שיחות מתאימות.</p>`;
  } catch (err) {
    body.innerHTML = `<p class="loss-axis-note">${escapeHtml(/[א-ת]/.test(err?.message || "") ? err.message : "טעינת השיחות נכשלה.")}</p>`;
  } finally {
    delete asrCandidates.dataset.loading;
  }
});
