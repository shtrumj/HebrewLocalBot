/**
 * Compact call players that match the admin shell.
 * The real <audio> element stays in the DOM so karaoke and turn playback keep working.
 */

const PLAY_ICON = `<svg viewBox="0 0 24 24" aria-hidden="true" width="16" height="16"><path fill="currentColor" d="M8 5.5v13l11-6.5-11-6.5z"/></svg>`;
const PAUSE_ICON = `<svg viewBox="0 0 24 24" aria-hidden="true" width="16" height="16"><path fill="currentColor" d="M7 5h3.2v14H7V5zm6.8 0H17v14h-3.2V5z"/></svg>`;

function formatTime(seconds) {
  const n = Number(seconds);
  if (!Number.isFinite(n) || n < 0) return "0:00";
  const total = Math.floor(n);
  const m = Math.floor(total / 60);
  const s = String(total % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function callPlayerMarkup(label, src) {
  const safeLabel = escapeHtml(label || "הקלטה");
  const safeSrc = escapeHtml(src);
  return `
    <div class="hlb-player">
      <audio preload="metadata" src="${safeSrc}"></audio>
      <button type="button" class="hlb-play" aria-label="נגן ${safeLabel}">${PLAY_ICON}</button>
      <div class="hlb-player-body">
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
  const playing = !audio.paused && !audio.ended;
  btn.innerHTML = playing ? PAUSE_ICON : PLAY_ICON;
  const label = player.querySelector(".hlb-player-label")?.textContent || "";
  btn.setAttribute("aria-label", playing ? `השהה ${label}` : `נגן ${label}`);
  player.classList.toggle("is-playing", playing);
}

export function bindCallPlayers(root) {
  if (!root) return;
  const players = [...root.querySelectorAll(".hlb-player")];
  const pauseOthers = (current) => {
    for (const player of players) {
      if (player === current) continue;
      const other = player.querySelector("audio");
      if (other && !other.paused) other.pause();
    }
  };
  for (const player of players) {
    const audio = player.querySelector("audio");
    const btn = player.querySelector(".hlb-play");
    const seek = player.querySelector(".hlb-seek");
    if (!audio || !btn || !seek) continue;
    const sync = () => paint(player);
    btn.addEventListener("click", async () => {
      if (audio.paused || audio.ended) {
        pauseOthers(player);
        try {
          await audio.play();
        } catch (_) {
          /* autoplay / decode */
        }
      } else {
        audio.pause();
      }
      sync();
    });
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
    for (const event of ["timeupdate", "play", "pause", "ended", "loadedmetadata", "durationchange"]) {
      audio.addEventListener(event, sync);
    }
    sync();
  }
}
