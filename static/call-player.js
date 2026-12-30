/**
 * Compact call players that match the admin shell.
 * The real <audio> element stays in the DOM so karaoke and turn playback keep working.
 * Correction decks add seek, speed, and loop controls for deciphering a clip.
 */

const PLAY_ICON = `<svg viewBox="0 0 24 24" aria-hidden="true" width="16" height="16"><path fill="currentColor" d="M8 5.5v13l11-6.5-11-6.5z"/></svg>`;
const PAUSE_ICON = `<svg viewBox="0 0 24 24" aria-hidden="true" width="16" height="16"><path fill="currentColor" d="M7 5h3.2v14H7V5zm6.8 0H17v14h-3.2V5z"/></svg>`;
const RATE_KEY = "hlb-correction-rate";
const RATE_STEPS = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2];
const RATE_PRESETS = [0.5, 0.75, 1, 1.25, 1.5, 2];

function formatTime(seconds) {
  const n = Number(seconds);
  if (!Number.isFinite(n) || n < 0) return "0:00";
  const total = Math.floor(n);
  const m = Math.floor(total / 60);
  const s = String(total % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function formatRate(rate) {
  const n = Number(rate);
  if (!Number.isFinite(n)) return "1";
  return String(Math.round(n * 100) / 100);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function savedPlaybackRate() {
  try {
    const n = Number(sessionStorage.getItem(RATE_KEY));
    if (n >= 0.5 && n <= 2) return n;
  } catch (_) {
    /* private mode */
  }
  return 1;
}

function rememberRate(rate) {
  try {
    sessionStorage.setItem(RATE_KEY, String(rate));
  } catch (_) {
    /* private mode */
  }
}

export function seekAudio(audio, delta) {
  if (!audio) return;
  const duration = Number.isFinite(audio.duration) ? audio.duration : 0;
  const next = Math.max(0, (Number(audio.currentTime) || 0) + delta);
  audio.currentTime = duration ? Math.min(duration, next) : next;
}

export function stepPlaybackRate(audio, direction) {
  if (!audio) return 1;
  const current = Number(audio.playbackRate) || 1;
  let index = RATE_STEPS.findIndex((rate) => Math.abs(rate - current) < 0.02);
  if (index < 0) {
    index = RATE_STEPS.findIndex((rate) => rate >= current);
    if (index < 0) index = RATE_STEPS.length - 1;
  }
  const next = RATE_STEPS[Math.max(0, Math.min(RATE_STEPS.length - 1, index + direction))];
  audio.playbackRate = next;
  rememberRate(next);
  return next;
}

function pauseAllExcept(current) {
  for (const audio of document.querySelectorAll(".hlb-player audio")) {
    if (audio !== current && !audio.paused) audio.pause();
  }
}

function bufferedThrough(audio, time) {
  const target = Number(time);
  if (!audio || !Number.isFinite(target) || target <= 0) return false;
  for (let i = 0; i < audio.buffered.length; i += 1) {
    if (audio.buffered.start(i) <= 0.05 && audio.buffered.end(i) >= target - 0.05) return true;
  }
  return Number.isFinite(audio.duration) && audio.buffered.length > 0
    && audio.buffered.end(audio.buffered.length - 1) >= audio.duration - 0.05;
}

function rangeBuffered(audio, untilTime) {
  const target = Number(untilTime);
  if (!Number.isFinite(target)) return audio.readyState >= 3;
  const from = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
  for (let i = 0; i < audio.buffered.length; i += 1) {
    if (audio.buffered.start(i) <= from + 0.08 && audio.buffered.end(i) >= target - 0.04) return true;
  }
  if (Number.isFinite(audio.duration) && bufferedThrough(audio, audio.duration)) return true;
  return audio.readyState >= 4;
}

export function waitForPlaybackReady(audio, { untilTime = null, timeoutMs = 8000 } = {}) {
  if (!audio) return Promise.resolve();
  audio.preload = "auto";
  const ready = () => {
    if (audio.error) return true;
    if (audio.readyState < 1) return false;
    if (untilTime == null) {
      const duration = Number(audio.duration);
      if (Number.isFinite(duration) && duration > 0 && duration <= 45) return bufferedThrough(audio, duration);
      return audio.readyState >= 3;
    }
    return rangeBuffered(audio, untilTime);
  };
  if (ready()) return Promise.resolve();
  if (audio.readyState === 0) {
    try {
      audio.load();
    } catch (_) {
      /* ignore */
    }
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };
    const check = () => {
      if (ready()) finish();
    };
    const events = ["loadedmetadata", "loadeddata", "canplay", "canplaythrough", "progress", "durationchange", "error"];
    const cleanup = () => {
      clearTimeout(timer);
      for (const event of events) audio.removeEventListener(event, check);
    };
    for (const event of events) audio.addEventListener(event, check);
    const timer = setTimeout(finish, timeoutMs);
    check();
  });
}

export function waitForSeek(audio, time) {
  const target = Math.max(0, Number(time) || 0);
  if (!audio) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      audio.removeEventListener("seeked", finish);
      clearTimeout(timer);
      resolve();
    };
    if (!audio.seeking && Math.abs((Number(audio.currentTime) || 0) - target) < 0.04) {
      resolve();
      return;
    }
    audio.addEventListener("seeked", finish);
    const timer = setTimeout(finish, 1500);
    try {
      audio.currentTime = target;
    } catch (_) {
      finish();
    }
  });
}

let playRequest = 0;

async function toggleAudio(audio) {
  if (!audio) return;
  const player = audio.closest(".hlb-player");
  if (player?.classList.contains("is-buffering")) {
    playRequest += 1;
    player.classList.remove("is-buffering");
    player.querySelector(".hlb-play")?.removeAttribute("aria-busy");
    paint(player);
    return;
  }
  if (audio.paused || audio.ended) {
    const token = ++playRequest;
    pauseAllExcept(audio);
    player?.classList.add("is-buffering");
    player?.querySelector(".hlb-play")?.setAttribute("aria-busy", "true");
    if (player) paint(player);
    try {
      if (audio.ended) audio.currentTime = 0;
      await waitForPlaybackReady(audio);
      if (token !== playRequest) return;
      await audio.play();
    } catch (_) {
      /* autoplay / decode */
    } finally {
      if (token === playRequest) {
        player?.classList.remove("is-buffering");
        player?.querySelector(".hlb-play")?.removeAttribute("aria-busy");
        if (player) paint(player);
      }
    }
  } else {
    playRequest += 1;
    audio.pause();
  }
}

function deckMarkup(label, mode) {
  const play = `<button type="button" class="hlb-play" aria-label="נגן ${label}">${PLAY_ICON}</button>`;
  const start =
    mode === "full"
      ? `<button type="button" class="hlb-deck-btn" data-act="start">התחלה</button>`
      : "";
  const loop =
    mode === "full"
      ? `<button type="button" class="hlb-deck-btn" data-act="loop" aria-pressed="false">לולאה</button>`
      : "";
  const rates =
    mode === "full"
      ? `<div class="hlb-rates" role="group" aria-label="מהירות השמעה">${RATE_PRESETS.map(
          (rate) =>
            `<button type="button" class="hlb-rate-btn" dir="ltr" data-rate="${rate}" aria-pressed="false">${formatRate(rate)}×</button>`
        ).join("")}</div>`
      : "";
  return `
    <div class="hlb-deck" role="group" aria-label="פקדי פענוח">
      ${start}
      <button type="button" class="hlb-deck-btn" data-act="back" dir="ltr" aria-label="אחורה 5 שניות">−5</button>
      ${play}
      <button type="button" class="hlb-deck-btn" data-act="forward" dir="ltr" aria-label="קדימה 5 שניות">+5</button>
      <button type="button" class="hlb-deck-btn" data-act="slower" aria-label="האט">האט</button>
      <span class="hlb-rate" dir="ltr">1×</span>
      <button type="button" class="hlb-deck-btn" data-act="faster" aria-label="האץ">האץ</button>
      ${loop}
    </div>
    ${rates}`;
}

export function callPlayerMarkup(label, src, options = {}) {
  const safeLabel = escapeHtml(label || "הקלטה");
  const safeSrc = escapeHtml(src);
  const preload = options.preload === "none" ? "none" : "metadata";
  const deck = options.deck === "full" || options.deck === "slim" ? options.deck : "";
  const srcAttr = safeSrc ? ` src="${safeSrc}"` : "";
  const play = `<button type="button" class="hlb-play" aria-label="נגן ${safeLabel}">${PLAY_ICON}</button>`;
  return `
    <div class="hlb-player${deck ? " hlb-player-deck" : ""}">
      <audio preload="${preload}"${srcAttr}></audio>
      ${deck ? "" : play}
      <div class="hlb-player-body">
        ${deck ? deckMarkup(safeLabel, deck) : ""}
        <div class="hlb-player-top">
          <span class="hlb-player-label">${safeLabel}</span>
          <span class="hlb-player-time" dir="ltr">0:00 / 0:00</span>
        </div>
        <input class="hlb-seek" type="range" min="0" max="1000" value="0" step="1" dir="ltr" aria-label="מיקום ב${safeLabel}" />
      </div>
    </div>`;
}

function paint(player) {
  const audio = player.querySelector("audio");
  const btn = player.querySelector(".hlb-play");
  const time = player.querySelector(".hlb-player-time");
  const seek = player.querySelector(".hlb-seek");
  if (!audio || !btn || !time || !seek) return;
  const duration = Number.isFinite(audio.duration) ? audio.duration : 0;
  const current = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
  time.textContent = `${formatTime(current)} / ${duration ? formatTime(duration) : "0:00"}`;
  if (!seek.dataset.scrubbing) {
    const pct = duration ? Math.min(1000, Math.round((current / duration) * 1000)) : 0;
    seek.value = String(pct);
    seek.style.setProperty("--pct", `${pct / 10}%`);
  }
  const buffering = player.classList.contains("is-buffering");
  const playing = !audio.paused && !audio.ended;
  btn.innerHTML = playing ? PAUSE_ICON : PLAY_ICON;
  const label = player.querySelector(".hlb-player-label")?.textContent || "";
  btn.setAttribute("aria-label", buffering ? `טוען ${label}` : playing ? `השהה ${label}` : `נגן ${label}`);
  btn.setAttribute("aria-busy", buffering ? "true" : "false");
  player.classList.toggle("is-playing", playing);
  const rateEl = player.querySelector(".hlb-rate");
  if (rateEl) rateEl.textContent = `${formatRate(audio.playbackRate)}×`;
  for (const rateBtn of player.querySelectorAll(".hlb-rate-btn")) {
    const on = Math.abs(Number(rateBtn.dataset.rate) - audio.playbackRate) < 0.02;
    rateBtn.classList.toggle("is-on", on);
    rateBtn.setAttribute("aria-pressed", on ? "true" : "false");
  }
  const loopBtn = player.querySelector("[data-act='loop']");
  if (loopBtn) {
    loopBtn.classList.toggle("is-on", audio.loop);
    loopBtn.setAttribute("aria-pressed", audio.loop ? "true" : "false");
  }
}

function isEditable(node) {
  if (!(node instanceof Element)) return false;
  const tag = node.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const type = (node.getAttribute("type") || "text").toLowerCase();
    return !["button", "checkbox", "radio", "range", "submit"].includes(type);
  }
  return node.isContentEditable;
}

function audioForShortcut(event) {
  const studio = document.getElementById("correctionStudio");
  if (studio?.open && studio.contains(event.target)) {
    return studio.querySelector(".hlb-player audio");
  }
  const player = event.target?.closest?.(".hlb-player-deck");
  return player?.querySelector("audio") || null;
}

let keysBound = false;
function bindTranscriptKeys() {
  if (keysBound) return;
  keysBound = true;
  document.addEventListener("keydown", (event) => {
    if (event.altKey || (event.repeat && event.code === "Space")) return;
    const typing = isEditable(event.target);
    if (typing && !(event.ctrlKey || event.metaKey)) return;
    const audio = audioForShortcut(event);
    if (!audio) return;
    const onSeek = event.target?.classList?.contains("hlb-seek");
    if (event.code === "Space") {
      event.preventDefault();
      toggleAudio(audio);
      return;
    }
    if (onSeek && !event.ctrlKey && !event.metaKey) return;
    if (event.code === "ArrowLeft") {
      event.preventDefault();
      seekAudio(audio, -5);
    } else if (event.code === "ArrowRight") {
      event.preventDefault();
      seekAudio(audio, 5);
    } else if (event.code === "ArrowDown") {
      event.preventDefault();
      stepPlaybackRate(audio, -1);
    } else if (event.code === "ArrowUp") {
      event.preventDefault();
      stepPlaybackRate(audio, 1);
    } else if (!typing && event.code === "Home") {
      event.preventDefault();
      audio.currentTime = 0;
    } else if (!typing && event.code === "KeyL" && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      audio.loop = !audio.loop;
      paint(audio.closest(".hlb-player"));
    }
  });
}

export function bindCallPlayers(root) {
  if (!root) return;
  bindTranscriptKeys();
  const players = [...root.querySelectorAll(".hlb-player")];
  for (const player of players) {
    if (player.dataset.bound === "1") continue;
    player.dataset.bound = "1";
    const audio = player.querySelector("audio");
    const btn = player.querySelector(".hlb-play");
    const seek = player.querySelector(".hlb-seek");
    if (!audio || !btn || !seek) continue;
    const sync = () => paint(player);
    btn.addEventListener("click", () => toggleAudio(audio));
    player.querySelector("[data-act='back']")?.addEventListener("click", () => seekAudio(audio, -5));
    player.querySelector("[data-act='forward']")?.addEventListener("click", () => seekAudio(audio, 5));
    player.querySelector("[data-act='start']")?.addEventListener("click", () => {
      audio.currentTime = 0;
    });
    player.querySelector("[data-act='slower']")?.addEventListener("click", () => stepPlaybackRate(audio, -1));
    player.querySelector("[data-act='faster']")?.addEventListener("click", () => stepPlaybackRate(audio, 1));
    player.querySelector("[data-act='loop']")?.addEventListener("click", () => {
      audio.loop = !audio.loop;
      sync();
    });
    for (const rateBtn of player.querySelectorAll(".hlb-rate-btn")) {
      rateBtn.addEventListener("click", () => {
        const rate = Number(rateBtn.dataset.rate);
        if (!Number.isFinite(rate)) return;
        audio.playbackRate = rate;
        rememberRate(rate);
        sync();
      });
    }
    seek.addEventListener("pointerdown", () => {
      seek.dataset.scrubbing = "1";
    });
    const release = () => {
      delete seek.dataset.scrubbing;
      sync();
    };
    seek.addEventListener("pointerup", release);
    seek.addEventListener("pointercancel", release);
    seek.addEventListener("input", () => {
      const duration = Number.isFinite(audio.duration) ? audio.duration : 0;
      const pct = Number(seek.value) / 10;
      seek.style.setProperty("--pct", `${pct}%`);
      if (duration) audio.currentTime = (Number(seek.value) / 1000) * duration;
    });
    for (const event of ["timeupdate", "play", "pause", "ended", "loadedmetadata", "durationchange", "ratechange"]) {
      audio.addEventListener(event, sync);
    }
    if (player.classList.contains("hlb-player-deck")) {
      audio.addEventListener("loadedmetadata", () => {
        if (audio.dataset.rateReady === "1") return;
        audio.dataset.rateReady = "1";
        audio.playbackRate = savedPlaybackRate();
        sync();
      });
    }
    // A long list must not range-request every clip on first paint.
    // Load the header only once the player is near the screen.
    if (audio.preload === "none" && "IntersectionObserver" in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          if (!entries.some((entry) => entry.isIntersecting)) return;
          audio.preload = "metadata";
          observer.disconnect();
        },
        { rootMargin: "120px" }
      );
      observer.observe(player);
    }
    sync();
  }
}
