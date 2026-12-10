export function looseEntries(loose) {
  const out = [];
  const seen = new Set();
  for (const item of loose || []) {
    const entry =
      typeof item === "string"
        ? { text: item.trim(), alt: "", level: "call" }
        : {
            text: String(item?.text || "").trim(),
            alt: String(item?.alt || "").trim(),
            level: String(item?.level || "call"),
          };
    if (!entry.text) continue;
    const prev = out.find((row) => row.text === entry.text);
    if (prev) {
      if (!prev.alt && entry.alt) prev.alt = entry.alt;
      continue;
    }
    if (seen.has(entry.text)) continue;
    seen.add(entry.text);
    out.push(entry);
  }
  return out;
}

export function mergeLoose(...groups) {
  return looseEntries(groups.flat());
}

export function highlightLoose(text, loose, escapeHtml, options = {}) {
  let html = escapeHtml(text || "");
  const items = looseEntries(loose).sort((a, b) => b.text.length - a.text.length);
  for (const item of items) {
    const needle = escapeHtml(item.text).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (!needle) continue;
    const re = new RegExp(
      `(?<![\\u0590-\\u05FF])${needle}(?![\\u0590-\\u05FF])`,
      "g"
    );
    html = html.replace(re, (match, offset, whole) => {
      const before = whole.slice(0, offset);
      if (before.lastIndexOf("<") > before.lastIndexOf(">")) return match;
      const open = (before.match(/<mark\b/g) || []).length;
      const close = (before.match(/<\/mark>/g) || []).length;
      if (open > close) return match;
      const title = item.alt
        ? `זוהה: ${item.text} · הצעה: ${item.alt}`
        : `זוהה: ${item.text}`;
      // Keep detected as-is (names like מריאנה / דקס).
      const keep = options.approve
        ? `<button type="button" class="loose-approve loose-keep" data-role="keep" data-term="${escapeHtml(
            item.text
          )}" title="השאר את המילה שזוהתה" aria-label="השאר את המילה שזוהתה">✓</button>`
        : "";
      const alt = item.alt
        ? `<span class="loose-alt">${escapeHtml(item.alt)}</span>`
        : "";
      // Accept suggested replacement.
      const approve =
        options.approve && item.alt
          ? `<button type="button" class="loose-approve" data-role="approve" data-from="${escapeHtml(
              item.text
            )}" data-to="${escapeHtml(
              item.alt
            )}" title="אשר הצעה" aria-label="אשר הצעה">✓</button>`
          : "";
      return `<mark class="loose-word" data-level="${escapeHtml(
        item.level
      )}" title="${escapeHtml(title)}">${match}</mark>${keep}${alt}${approve}`;
    });
  }
  return html;
}
