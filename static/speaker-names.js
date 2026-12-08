const GREETING =
  /(?:^|[.!?]\s+)(?:אהלן|היי|הי|שלום|הלו|יאללה)\s+([א-ת]{2,12})/;
const NOT_NAME = new Set([
  "של", "את", "על", "עם", "מה", "זה", "זו", "לא", "כן", "אני", "אתה",
  "היא", "הוא", "יש", "אין", "כל", "גם", "רק", "עוד", "כבר", "טוב",
  "שלום", "היי", "הי", "אה", "או", "אם", "כי", "אז", "פה", "שם",
  "לי", "לך", "לו", "לה", "נשמע", "אחי", "יאללה", "אהלן", "הלו",
  "בוקר", "ביי", "בסדר", "תודה",
]);

function addressed(text) {
  const match = String(text || "").match(GREETING);
  if (!match) return "";
  const name = match[1];
  return NOT_NAME.has(name) ? "" : name;
}

export function speakerNamesFromCall(call) {
  const names = { ...(call?.speaker_names || {}) };
  const segments = Array.isArray(call?.segments) ? call.segments : [];
  for (const seg of segments) {
    if (seg?.display_name && seg.speaker && !names[seg.speaker]) {
      names[seg.speaker] = seg.display_name;
    }
  }
  const other = { agent: "caller", caller: "agent" };
  for (const seg of segments) {
    const heard = addressed(seg?.text);
    const side = other[seg?.speaker];
    if (!heard || !side || names[side]) continue;
    names[side] = heard;
  }
  return names;
}
