/**
 * Karaoke-style transcript highlighting while the full recording plays.
 */

export function activeTurnIndexAt(turns, timeSec) {
  const t = Number(timeSec);
  if (!Array.isArray(turns) || !turns.length || !Number.isFinite(t)) return -1;
  let fallback = -1;
  for (let i = 0; i < turns.length; i++) {
    const t0 = Number(turns[i]?.t0);
    if (!Number.isFinite(t0)) continue;
    let t1 = Number(turns[i]?.t1);
    if (!Number.isFinite(t1) || t1 <= t0) {
      const next = Number(turns[i + 1]?.t0);
      t1 = Number.isFinite(next) ? next : t0 + 2.5;
    }
    if (t >= t0 && t < t1) return i;
    if (t0 <= t) fallback = i;
  }
  return fallback;
}

export function clearKaraokeActive(speakersRoot) {
  speakersRoot
    ?.querySelectorAll?.(".speaker-turn.is-karaoke")
    ?.forEach((el) => el.classList.remove("is-karaoke"));
}

export function syncKaraokeHighlight(
  speakersRoot,
  turns,
  timeSec,
  { scroll = true } = {}
) {
  const index = activeTurnIndexAt(turns, timeSec);
  const articles = [
    ...(speakersRoot?.querySelectorAll?.("article.speaker-turn[data-turn-index]") ||
      []),
  ];
  let activeEl = null;
  for (const el of articles) {
    const on = Number(el.dataset.turnIndex) === index;
    el.classList.toggle("is-karaoke", on);
    if (on) activeEl = el;
  }
  if (scroll && activeEl && !activeEl.classList.contains("editing")) {
    const container = speakersRoot;
    if (container) {
      const cRect = container.getBoundingClientRect();
      const aRect = activeEl.getBoundingClientRect();
      const visible =
        aRect.top >= cRect.top + 12 && aRect.bottom <= cRect.bottom - 12;
      if (!visible) {
        activeEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
  }
  return index;
}

/**
 * Bind timeupdate on the mixed (full) recording. Returns an unbind function.
 */
export function bindMixedAudioKaraoke({
  audioRoot,
  speakersRoot,
  getTurns,
  mixedSrcIncludes = "/audio/mixed",
}) {
  const audios = [...(audioRoot?.querySelectorAll?.("audio") || [])];
  if (!audios.length) return () => {};
  const srcOf = (audio) => audio.currentSrc || audio.src || "";
  const mixed =
    audios.find((audio) => srcOf(audio).includes(mixedSrcIncludes)) || audios[0];
  if (!mixed) return () => {};

  let lastIndex = -1;

  const tick = ({ scroll } = {}) => {
    const turns = typeof getTurns === "function" ? getTurns() || [] : [];
    const idx = activeTurnIndexAt(turns, mixed.currentTime);
    const shouldScroll = scroll ?? idx !== lastIndex;
    if (idx !== lastIndex || shouldScroll) {
      syncKaraokeHighlight(speakersRoot, turns, mixed.currentTime, {
        scroll: shouldScroll,
      });
      lastIndex = idx;
    }
  };

  const onTimeUpdate = () => tick({ scroll: undefined });
  const onSeeked = () => {
    lastIndex = -1;
    tick({ scroll: true });
  };
  const onPlay = () => tick({ scroll: true });
  const onEnded = () => {
    clearKaraokeActive(speakersRoot);
    lastIndex = -1;
  };

  mixed.addEventListener("timeupdate", onTimeUpdate);
  mixed.addEventListener("seeked", onSeeked);
  mixed.addEventListener("play", onPlay);
  mixed.addEventListener("ended", onEnded);

  return () => {
    mixed.removeEventListener("timeupdate", onTimeUpdate);
    mixed.removeEventListener("seeked", onSeeked);
    mixed.removeEventListener("play", onPlay);
    mixed.removeEventListener("ended", onEnded);
    clearKaraokeActive(speakersRoot);
    lastIndex = -1;
  };
}
