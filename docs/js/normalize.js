// Brings a log line into the form of the training data, step by step as src/normalize.py does it.
"use strict";

// Python's idea of whitespace and of a word character differs a little from JavaScript's, so both are spelled out
const SPACE = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const SPACES = new RegExp(`[${SPACE}]+`, "u");
const NUMBER = "-?\\p{Nd}+(?:\\.\\p{Nd}+)?";
const NAME = "[A-Za-z][A-Za-z_]*";
const IS_NAME = new RegExp(`^${NAME}$`);
const BRACKET_TAG = /^\[([A-Za-z_|]+)\](?: |$)/;
const BRACKET_FIELD = new RegExp(`^(${NAME})=(${NUMBER})([^ ]*)$`, "u");
const KV_FIELD = new RegExp(`^(${NAME}): (${NUMBER})(?: ([^ ]+))?$`, "u");
const ADDRESS = /^0x[0-9A-Fa-f]{6}$/;
const TIME = /^(?:[01]\p{Nd}|2[0-3]):[0-5]\p{Nd}:[0-5]\p{Nd}$/u;
const MARK = "\ue000"; // stands before a JSON number, which is kept as text so that 9.30 stays 9.30

// character -> byte of Windows-1252; five bytes stand for nothing
const WINDOWS_1252 = new Map(Array.from({ length: 256 }, (_, byte) => byte)
  .filter((byte) => ![0x81, 0x8d, 0x8f, 0x90, 0x9d].includes(byte))
  .map((byte) => [new TextDecoder("windows-1252").decode(new Uint8Array([byte])), byte]));

/** "KRÄ°TÄ°K" -> "KRİTİK": UTF-8 that was read as Windows-1252. */
function repairMojibake(text) {
  const bytes = [...text].map((char) => WINDOWS_1252.get(char));
  if (!/[ÂÃÄÅÌ]/.test(text) || bytes.includes(undefined)) return text;
  try {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(new Uint8Array(bytes));
  } catch {
    return text;
  }
}

function parseCodes(names) {
  const codes = names.map((name) => {
    if (typeof name !== "string" || !IS_NAME.test(name)) throw new Error("bad tag");
    return name.toUpperCase();
  });
  if (!codes.length || new Set(codes).size !== codes.length) throw new Error("bad tag");
  return codes;
}

/** Check [name, value, unit] triples. Units must be all present or all missing, otherwise the line was cut. */
function parseFields(triples, { sensors, units }) {
  const fields = new Map();
  for (const [text, value, written] of triples) {
    const name = text.toUpperCase();
    if (fields.has(name)) throw new Error("repeated field");
    const unit = written ? units.get(written.toLowerCase()) ?? written : "";
    if (sensors.has(name) && unit && unit !== sensors.get(name)) throw new Error("wrong unit");
    fields.set(name, { value, unit });
  }
  const taking = [...fields].filter(([name]) => sensors.get(name) !== "");
  const written = taking.filter(([, { unit }]) => unit).length;
  if (written && written < taking.length) throw new Error("units on only some values");
  return fields;
}

/** Optional address and time stamp, in this order. */
function parseMeta(parts, separator) {
  let address = null, time = null;
  for (const part of parts) {
    const [key, ...rest] = part.split(separator);
    const value = rest.join(separator);
    if (key.toLowerCase() === "addr" && address === null && time === null && ADDRESS.test(value))
      address = "0x" + value.slice(2).toUpperCase();
    else if (key.toLowerCase() === "ts" && time === null && TIME.test(value)) time = value;
    else throw new Error("unreadable part");
  }
  return { address, time };
}

const matchAll = (items, pattern) => items.map((item) => {
  const match = pattern.exec(item);
  if (!match) throw new Error("unreadable field");
  return [match[1], match[2], match[3] ?? ""];
});

/** [BAT_CRIT] BAT_VOLT=9.36V ALT=220m | ADDR:0x51CE97 | TS:14:45:22 */
function parseBracket(line, names) {
  let [head, ...meta] = line.split(" | ");
  const tag = BRACKET_TAG.exec(head);
  const codes = tag ? parseCodes(tag[1].split("|")) : [];
  if (tag) head = head.slice(tag[0].length);
  const fields = parseFields(head ? matchAll(head.split(" "), BRACKET_FIELD) : [], names);
  return { syntax: "bracket", codes, fields, ...parseMeta(meta, ":") };
}

/** BAT_CRIT; BAT_VOLT: 9.36 V, ALT: 220 m; addr: 0x51CE97; ts: 14:45:22 */
function parseKv(line, names) {
  const segments = line.split("; ");
  const codes = segments[0].includes(":") ? [] : parseCodes(segments.shift().split("+"));
  const isMeta = (segment) => /^(?:addr|ts):/i.test(segment);
  const fields = parseFields(segments.length && !isMeta(segments[0])
    ? matchAll(segments.shift().split(", "), KV_FIELD) : [], names);
  return { syntax: "kv", codes, fields, ...parseMeta(segments, ": ") };
}

/** {"event": "BAT_CRIT", "BAT_VOLT": 9.36, "ALT": 220, "addr": "0x51CE97", "ts": "14:45:22"} */
function parseJson(line, names) {
  const data = JSON.parse(line.replace(/"(?:[^"\\]|\\.)*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
    (token) => token.startsWith('"') ? token : `"${MARK}${token}"`));
  if (data === null || typeof data !== "object" || Array.isArray(data)) throw new Error("not a JSON object");
  const items = Object.entries(data);
  const isNumber = (value) => typeof value === "string" && value.startsWith(MARK);
  const isMeta = (key) => /^(?:addr|ts)$/i.test(key);
  let codes = [];
  if (items.length && items[0][0].toLowerCase() === "event") {
    const value = items.shift()[1];
    codes = parseCodes(Array.isArray(value) ? value : [value]);
  }
  const written = items.filter(([key]) => !isMeta(key)), meta = items.slice(written.length);
  if (meta.some(([key, value]) => !isMeta(key) || isNumber(value))) throw new Error("address and time must come last");
  if (!written.every(([key, value]) => IS_NAME.test(key) && isNumber(value))) throw new Error("bad field");
  const fields = parseFields(written.map(([key, value]) => [key, value.slice(1), ""]), names);
  return { syntax: "json", codes, fields, ...parseMeta(meta.map(([key, value]) => `${key}:${value}`), ":") };
}

/** Read a log line; null if it is not in one of the three syntaxes, or if it mixes known and unknown names. */
function parseLog(line, names) {
  const parse = line.startsWith("{") ? parseJson : line.startsWith("[") || line.includes("=") ? parseBracket : parseKv;
  let parsed;
  try {
    parsed = parse(line, names);
  } catch {
    return null;
  }
  const { codes, fields } = parsed;
  const isCode = (name) => names.codes.has(name), isSensor = (name) => names.sensors.has(name);
  if (!codes.length && !fields.size) return null;
  if (codes.every(isCode) && [...fields.keys()].every(isSensor)) return parsed;
  return [...codes, ...fields.keys()].some((name) => isCode(name) || isSensor(name)) ? null : parsed;
}

/** Write a line in the one form that the model was trained on. */
function writeLog({ syntax, codes, fields, address, time }) {
  const items = [...fields].map(([name, { value, unit }]) => ({ name, value, unit }));
  if (syntax === "json") {
    const quoted = codes.map((code) => `"${code}"`);
    return "{" + [
      ...(quoted.length ? [`"event": ${quoted.length > 1 ? `[${quoted.join(", ")}]` : quoted[0]}`] : []),
      ...items.map(({ name, value }) => `"${name}": ${value}`),
      ...(address ? [`"addr": "${address}"`] : []),
      ...(time ? [`"ts": "${time}"`] : []),
    ].join(", ") + "}";
  }
  if (syntax === "kv")
    return [codes.join("+"), items.map(({ name, value, unit }) => `${name}: ${value} ${unit}`.trimEnd()).join(", "),
      address && `addr: ${address}`, time && `ts: ${time}`].filter(Boolean).join("; ");
  const head = [codes.length ? `[${codes.join("|")}]` : "", ...items.map(({ name, value, unit }) => `${name}=${value}${unit}`)];
  return [head.filter(Boolean).join(" "), address && `ADDR:${address}`, time && `TS:${time}`].filter(Boolean).join(" | ");
}

/** What the model gets to read: repaired letters, single spaces and, if the line can be read, its standard form. */
function normalizeLog(text, names) {
  const line = repairMojibake(text).normalize("NFC").split(SPACES).filter(Boolean).join(" ");
  const parsed = /[=:;{[|]/.test(line) ? parseLog(line, names) : null;
  return parsed ? writeLog(parsed) : line;
}
