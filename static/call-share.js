import { speakerNamesFromCall } from "./speaker-names.js?v=1";
import { bindMixedAudioKaraoke } from "./karaoke-sync.js?v=1";
import { bindCallPlayers, callPlayerMarkup } from "./call-player.js?v=6";

function escapeHtml(value) {
  return String(value ?? "")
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

function formatDateTime(value, timeZone = "Asia/Jerusalem") {
  if (value == null || value === "") return "";
  const raw = String(value).trim();
  const dt = new Date(raw);
  if (Number.isNaN(dt.getTime())) return raw;
  try {
    return new Intl.DateTimeFormat("he-IL", {
      timeZone: timeZone || "Asia/Jerusalem",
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

function formatClock(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const whole = Math.floor(total);
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  const frac = Math.round((total - whole) * 10);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${frac}`;
}

function shareUuidFromPath() {
  const parts = location.pathname.split("/").filter(Boolean);
  const idx = parts.indexOf("calls");
  return idx >= 0 ? parts[idx + 1] || "" : "";
}

function buildTurns(segments) {
  const turns = [];
  for (const seg of segments || []) {
    const speaker = seg.speaker || "mixed";
    const text = (seg.text || "").trim();
    if (!text) continue;
    const last = turns[turns.length - 1];
    const gap =
      last && seg.t0 != null && last.t1 != null
        ? Number(seg.t0) - Number(last.t1)
        : 0;
    const combinedDur =
      last && seg.t1 != null && last.t0 != null ? Number(seg.t1) - Number(last.t0) : 0;
    const combinedChars = last ? `${last.text} ${text}`.trim().length : 0;
    if (
      last &&
      last.speaker === speaker &&
      gap < 0.8 &&
      combinedDur <= 8 &&
      combinedChars <= 140
    ) {
      last.text = `${last.text} ${text}`.trim();
      last.t1 = seg.t1 ?? last.t1;
      last.source_text = [last.source_text, seg.source_text].filter(Boolean).join(" ");
      last.source_language = last.source_language || seg.source_language || "";
    } else {
      turns.push({
        speaker,
        text,
        t0: seg.t0,
        t1: seg.t1,
        source_text: seg.source_text || "",
        source_language: seg.source_language || "",
      });
    }
  }
  return splitLongTurns(turns);
}

const LONG_TURN_SECONDS = 8;
const LONG_TURN_CHARS = 140;

function splitLongTurns(turns) {
  const out = [];
  for (const turn of turns || []) out.push(...splitLongTurn(turn));
  return out;
}

function splitLongTurn(turn) {
  const text = String(turn?.text || "").replace(/\s+/g, " ").trim();
  const start = Number(turn?.t0);
  const rawEnd = Number(turn?.t1);
  const t0 = Number.isFinite(start) ? start : 0;
  const t1 = Number.isFinite(rawEnd) && rawEnd > t0 ? rawEnd : t0;
  const duration = t1 - t0;
  if (!text || (duration <= LONG_TURN_SECONDS && text.length <= LONG_TURN_CHARS)) return [turn];
  const chunks = [];
  const tooLong = (chunk) =>
    duration * (chunk.length / Math.max(text.length, 1)) > LONG_TURN_SECONDS ||
    chunk.length > LONG_TURN_CHARS;
  for (const sentence of text.split(/(?<=[.!?])\s+/).map((part) => part.trim()).filter(Boolean)) {
    if (!tooLong(sentence)) {
      chunks.push(sentence);
      continue;
    }
    for (const clause of sentence.split(/(?<=[,،;:])\s+/).map((part) => part.trim()).filter(Boolean)) {
      if (!tooLong(clause)) {
        chunks.push(clause);
        continue;
      }
      const words = clause.split(/\s+/).filter(Boolean);
      let current = [];
      for (const word of words) {
        const trial = [...current, word].join(" ");
        if (current.length && tooLong(trial)) {
          chunks.push(current.join(" "));
          current = [word];
        } else current.push(word);
      }
      if (current.length) chunks.push(current.join(" "));
    }
  }
  if (chunks.length < 2) return [turn];
  const weights = chunks.map((chunk) => Math.max(chunk.length, 1));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let cursor = t0;
  let consumed = 0;
  return chunks.map((chunk, index) => {
    consumed += weights[index];
    let pieceEnd = t1;
    if (index < chunks.length - 1) {
      pieceEnd = t0 + duration * (consumed / total);
      pieceEnd = Math.min(Math.max(pieceEnd, cursor + 0.15), t1 - 0.15 * (chunks.length - index - 1));
    }
    const piece = {
      ...turn,
      text: chunk,
      t0: Math.round(cursor * 100) / 100,
      t1: Math.round(Math.max(pieceEnd, cursor + 0.05) * 100) / 100,
    };
    cursor = piece.t1;
    if (index === chunks.length - 1) piece.t1 = Math.round(t1 * 100) / 100;
    return piece;
  });
}

function downloadText(filename, body) {
  const blob = new Blob([body], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

const shareTitle = document.getElementById("shareTitle");
const shareMeta = document.getElementById("shareMeta");
const shareStatus = document.getElementById("shareStatus");
const shareAudio = document.getElementById("shareAudio");
const shareSpeakers = document.getElementById("shareSpeakers");
const exportBtn = document.getElementById("exportBtn");
const copyLinkBtn = document.getElementById("copyLinkBtn");

let activePayload = null;
let activeTurns = [];
let unbindKaraoke = null;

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
  if (!shareAudio || !shareSpeakers) return;
  unbindKaraoke = bindMixedAudioKaraoke({
    audioRoot: shareAudio,
    speakersRoot: shareSpeakers,
    getTurns: () => activeTurns,
  });
}

async function loadShare() {
  const uuid = shareUuidFromPath();
  if (!uuid || uuid.length < 16) {
    shareStatus.textContent = "קישור שיתוף לא תקין.";
    return;
  }
  stopKaraokeSync();
  try {
    const res = await fetch(`/api/calls/share/${encodeURIComponent(uuid)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const call = await res.json();
    call.speaker_names = speakerNamesFromCall(call);
    activePayload = call;
    activeTurns = buildTurns(call.segments);
    shareTitle.textContent = call.subject || call.channel || "תמליל שיחה";
    shareMeta.textContent = [
      formatDateTime(call.started_at, call.display_timezone),
      call.extension ? `שלוחה ${call.extension}` : "",
      call.vibe_label || "",
      (call.speakers || []).map((speaker) => speakerLabel(speaker, call.speaker_names)).join(" · "),
    ]
      .filter(Boolean)
      .join(" · ");

    const audio = call.audio || {};
    const kinds = [
      ["mixed", "הקלטה מלאה"],
      ["caller", "ערוץ לקוח"],
      ["agent", "ערוץ נציג"],
    ];
    shareAudio.innerHTML =
      kinds
        .filter(([k]) => audio[k])
        .map(([k, label]) =>
          callPlayerMarkup(
            label,
            `/api/calls/share/${encodeURIComponent(uuid)}/audio/${k}`
          )
        )
        .join("") || `<p class="live-empty">אין הקלטה זמינה לשיתוף זה.</p>`;
    bindCallPlayers(shareAudio);

    if (activeTurns.length) {
      const translatedNote =
        call.translated_from === "ru" || activeTurns.some((turn) => turn.source_language === "ru")
          ? `<p class="translate-note">התמליל תורגם מרוסית לעברית.</p>`
          : "";
      shareSpeakers.innerHTML = translatedNote + activeTurns
        .map(
          (t, index) => `
        <article class="speaker-turn ${t.speaker}" data-turn-index="${index}" data-t0="${t.t0 ?? ""}" data-t1="${t.t1 ?? ""}">
          <div class="who-row">
            <div class="who">${speakerLabel(t.speaker, call.speaker_names)}${
              t.t0 != null ? ` · ${Number(t.t0).toFixed(1)}s` : ""
            }</div>
          </div>
          <p dir="auto">${escapeHtml(t.text)}</p>
        </article>`
        )
        .join("");
    } else if ((call.text || "").trim()) {
      shareSpeakers.innerHTML = `<article class="speaker-turn mixed"><div class="who">תמליל</div><p dir="auto">${escapeHtml(
        call.text
      )}</p></article>`;
    } else {
      shareSpeakers.innerHTML = `<p class="live-empty">אין תמליל לשיתוף זה.</p>`;
    }
    exportBtn.disabled = !(activeTurns.length || (call.text || "").trim());
    shareStatus.textContent = "";
    document.title = `${shareTitle.textContent} · LineNote`;
    startKaraokeSync();
  } catch (err) {
    shareStatus.textContent = "לא ניתן לטעון את התמליל — ייתכן שהקישור אינו קיים.";
    shareSpeakers.innerHTML = "";
  }
}

exportBtn?.addEventListener("click", () => {
  if (!activePayload) return;
  const id = activePayload.share_uuid || "call";
  const lines = [
    `שיחה משותפת: ${id}`,
    activePayload.started_at
      ? `זמן: ${formatDateTime(activePayload.started_at, activePayload.display_timezone)}`
      : "",
    "תמליל עם הפרדת דוברים",
    "",
  ].filter(Boolean);
  if (activeTurns.length) {
    for (const t of activeTurns) {
      const when =
        t.t0 != null
          ? `[${formatClock(t.t0)}${t.t1 != null ? ` → ${formatClock(t.t1)}` : ""}] `
          : "";
      lines.push(`${when}${speakerLabel(t.speaker, activePayload.speaker_names)}`, t.text, "");
    }
  } else {
    lines.push(activePayload.text || "");
  }
  downloadText(`${id}-transcript.txt`, `${lines.join("\n").trim()}\n`);
  shareStatus.textContent = "התמליל יוצא עם הפרדת דוברים.";
});

copyLinkBtn?.addEventListener("click", async () => {
  const url = (activePayload?.share_url || "").trim() || location.href;
  let copied = false;
  try {
    if (navigator.clipboard?.writeText && window.isSecureContext) {
      await navigator.clipboard.writeText(url);
      copied = true;
    }
  } catch (_) {
    copied = false;
  }
  if (!copied) {
    const area = document.createElement("textarea");
    area.value = url;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.insetInlineStart = "-9999px";
    document.body.appendChild(area);
    area.select();
    try {
      copied = document.execCommand("copy");
    } catch (_) {
      copied = false;
    }
    area.remove();
  }
  if (copied) {
    copyLinkBtn.textContent = "✓";
    shareStatus.textContent = "הקישור הועתק.";
    window.setTimeout(() => {
      copyLinkBtn.textContent = "העתק קישור";
    }, 2000);
  } else {
    shareStatus.textContent = url;
  }
});

loadShare();
