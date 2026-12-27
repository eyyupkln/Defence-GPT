// Checks an explanation, as src/checks.py does it.
"use strict";

const LEVELS = ["Critical", "Warning", "Info"]; // most severe first
const NOT_VALUES = /\p{Nd}{4}-\p{Nd}{2}-\p{Nd}{2}T?|\p{Nd}{1,2}:\p{Nd}{2}:\p{Nd}{2}(?:\.\p{Nd}+)?Z?|0x[0-9A-Fa-f]+/gu;

/** The numbers of an explanation that the log does not contain. Dates, time stamps and addresses are not values. */
function numbersNotInLog(log, explanation) {
  const number = new RegExp(NUMBER, "gu"), allowed = new Set(log.replace(NOT_VALUES, " ").match(number));
  return (explanation.match(number) ?? []).filter((value) => !allowed.has(value));
}

/** The level of an explanation and the codes of the events that it names, found by the sentences of the training data. */
function eventsIn(explanation, { events, unknown }) {
  if (explanation === unknown) return { level: "Unknown", codes: [] };
  const place = ({ patterns }) => Math.min(...patterns.map((pattern) => pattern.exec(explanation)?.index ?? Infinity));
  const found = events.filter((event) => place(event) < Infinity).sort((a, b) => place(a) - place(b));
  return { level: LEVELS.find((level) => found.some((event) => event.level === level)), codes: found.map(({ code }) => code) };
}

/** What the reader should know before trusting the explanation of a log line. */
function warningsFor(log, explanation, { names, unknown }) {
  const invented = numbersNotInLog(log, explanation), parsed = parseLog(normalizeLog(log, names), names), warnings = [];
  if (invented.length)
    warnings.push(`Number not in the log: ${invented.join(", ")}. Do not trust this explanation.`);
  if (explanation.includes(unknown)) return warnings;
  if (!parsed) warnings.push("Unfamiliar log format: the model is wrong more often here.");
  else if (![...parsed.codes, ...parsed.fields.keys()].some((name) => names.trained.has(name.toLowerCase())))
    warnings.push("Names not seen in training: the model is wrong more often here.");
  return warnings;
}

/** Unpack model/model.json: the names and sentences that the functions above compare with. */
function readNames(data) {
  const pattern = (template) => new RegExp(
    template.split(/\{\w+\}/).map((text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join(NUMBER), "u");
  return {
    unknown: data.unknown,
    events: data.events.map((event) => ({ ...event, patterns: event.templates.map(pattern) })),
    names: {
      sensors: new Map(Object.entries(data.sensors)),
      units: new Map(Object.entries(data.units)),
      codes: new Set(data.events.map(({ code }) => code)),
      trained: new Set(data.trained_names),
    },
  };
}
