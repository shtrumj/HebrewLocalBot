export function looseEntries(loose) {
  const out = [];
  const seen = new Set();
  for (const item of loose || []) {
    const entry =
      typeof item === "string"
        ? { text: item.trim(), alt: "", alts: [], level: "call" }
        : {
            text: String(item?.text || "").trim(),
            alt: String(item?.alt || "").trim(),
            alts: [],
            level: String(item?.level || "call"),
          };
    const listed = Array.isArray(item?.alts) ? item.alts : [];
    for (const alt of listed) {
      const text = String(alt || "").trim();
      if (text && !entry.alts.includes(text)) entry.alts.push(text);
    }
    if (entry.alt && !entry.alts.includes(entry.alt)) entry.alts.unshift(entry.alt);
    if (!entry.alt && entry.alts.length) entry.alt = entry.alts[0];
    if (!entry.text) continue;
    const prev = out.find((row) => row.text === entry.text);
    if (prev) {
      for (const alt of entry.alts) {
        if (!prev.alts.includes(alt)) prev.alts.push(alt);
      }
      if (!prev.alt && prev.alts.length) prev.alt = prev.alts[0];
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
      const choices = (item.alts && item.alts.length ? item.alts : item.alt ? [item.alt] : []).slice(0, 4);
      const title = choices.length
        ? `זוהה: ${item.text} · הצעות: ${choices.join(" · ")}`
        : `זוהה: ${item.text}`;
      // Keep detected as-is (names like מריאנה / דקס).
      const keep = options.approve
        ? `<button type="button" class="loose-approve loose-keep" data-role="keep" data-term="${escapeHtml(
            item.text
          )}" title="השאר את המילה שזוהתה" aria-label="השאר את המילה שזוהתה">✓</button>`
        : "";
      const approveRole = options.fill ? "suggest" : "approve";
      const alts = choices
        .map((choice) => {
          const label = `<span class="loose-alt">${escapeHtml(choice)}</span>`;
          if (!options.approve) return label;
          return `${label}<button type="button" class="loose-approve" data-role="${approveRole}" data-from="${escapeHtml(
            item.text
          )}" data-to="${escapeHtml(
            choice
          )}" title="אשר הצעה" aria-label="אשר הצעה ${escapeHtml(choice)}">✓</button>`;
        })
        .join("");
      return `<mark class="loose-word" data-level="${escapeHtml(
        item.level
      )}" title="${escapeHtml(title)}">${match}</mark>${keep}${alts}`;
    });
  }
  return html;
}
