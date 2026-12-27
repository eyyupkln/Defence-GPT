// The page: loads the model, explains a line and shows how the model wrote the explanation.
"use strict";

const LINES = {
  known: [
    "[BAT_CRIT] BAT_VOLT=9.2V | TS:14:45:22",
    "GPS_SAT: 2, ALT: 140 m; ts: 14:45:22",
    '{"event": "VIBE_HIGH", "VIBE": 45.2}',
    "RPM=6100 BAT_VOLT=10.3V VIBE=72.5m/s/s",
    "[SYS_OK] BAT_VOLT=12.4V ALT=150m GPS_SAT=14",
  ],
  unseen: [
    "14:45:22,GPS_SAT,3,ALT,120",
    "RSSI -> -112dBm / ALT -> 150m",
    "battery voltage is 10.3 V; altitude is 140 m",
  ],
  doubtful: [
    "fuel lvl at 45 %",
    "time=14:45:22 level=info BAT_VOLT=11.652V GPS_SAT=9",
  ],
};
const MEANINGS = {
  BAT_LOW: "battery low", BAT_CRIT: "battery critical", CURR_HIGH: "current too high", TEMP_HIGH: "processor too hot",
  MOT_TEMP: "motor too hot", GPS_LOST: "GPS position lost", GPS_WEAK: "GPS inaccurate",
  EKF_FAIL: "position estimate unreliable", COMPASS_ERR: "compasses disagree", ALT_LOW: "flying too low",
  ALT_HIGH: "flying too high", SPD_HIGH: "flying too fast", MOT_STALL: "motor stalled", VIBE_HIGH: "strong vibration",
  COMM_FAIL: "radio link lost", LINK_DEGR: "radio link weak", WIND_HIGH: "strong wind", SYS_OK: "all systems normal",
  VALUES_OK: "all values normal",
};
const COPY_HEAD = 5; // layer 2, head 2: when the model copies a number, it looks at the digit that comes next

const $ = (id) => document.getElementById(id);
const pause = () => new Promise((done) => setTimeout(done)); // lets the browser draw and react
const percent = (share) => `${(100 * share).toFixed(share > 0.9995 ? 0 : 1)}%`;

/** element("button", { type: "button" }, "Open") */
function element(tag, properties = {}, ...children) {
  const created = Object.assign(document.createElement(tag), properties);
  created.append(...children);
  return created;
}

let model, tokenizer, knowledge;
let runs = 0; // a new line stops the explanation of the one before

async function fetchFile(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

async function loadModel() {
  const data = await (await fetchFile("model/model.json")).json();
  const weights = new Uint8Array(4 * data.parameters);
  let loaded = 0;
  for (const reader = (await fetchFile("model/weights.bin")).body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    weights.set(value, loaded);
    $("progress").value = (loaded += value.length) / weights.length;
  }
  if (loaded !== weights.length) throw new Error("the file with the weights is not complete");
  model = new TelemetryGPT(data.config, new Float32Array(weights.buffer));
  tokenizer = new Tokenizer(data);
  knowledge = readNames(data);
}

function showEvent(explanation) {
  const { level, codes } = eventsIn(explanation, knowledge);
  $("event").hidden = !level;
  if (level) $("event").replaceChildren(element("b", { className: level.toLowerCase() }, level),
    codes.map((code) => MEANINGS[code]).join(", ") || "not a known event");
}

/** A token as the reader sees it: a space inside it becomes a dot. */
const visible = (id) => tokenizer.tokens[id].replaceAll(" ", "·");

function chip(id, onSelect) {
  const special = id < SPECIAL_TOKENS ? "special" : "";
  if (!onSelect) return element("span", { className: special }, visible(id));
  const button = element("button", { type: "button", className: special, onclick: onSelect, onpointerenter: onSelect,
    onfocus: onSelect }, visible(id));
  button.setAttribute("aria-pressed", "false");
  return button;
}

/** Show the candidates for one written token and where the copying head looked before it was written. */
function select(step, number) {
  const chips = [...$("read").children, ...$("written").children], looks = step.looks[COPY_HEAD];
  chips.forEach((item, i) => { item.style.backgroundColor = i < looks.length ? `rgb(26 95 180 / ${0.6 * looks[i]})` : ""; });
  [...$("written").children].forEach((item, i) => item.setAttribute("aria-pressed", i === number));
  $("written").children[number].style.backgroundColor = "";
  const most = looks.indexOf(Math.max(...looks));
  $("most").textContent = `${percent(looks[most])} on “${chips[most].textContent}”`;
  const candidates = [...step.probabilities].map((share, id) => ({ share, id })).filter(({ share }) => share >= 0.0005);
  $("candidates").replaceChildren(...candidates.sort((a, b) => b.share - a.share).slice(0, 5).map(({ share, id }) => {
    const item = element("li", {}, element("span", {}, visible(id)), element("span", {}, percent(share)));
    item.style.setProperty("--share", share);
    return item;
  }));
}

/** Empty the answer; a message may take its place. */
function clear(message = "") {
  $("event").hidden = $("inside").hidden = true;
  $("explanation").textContent = $("explanation").className = $("most").textContent = "";
  for (const id of ["warnings", "read", "written", "candidates"]) $(id).replaceChildren();
  $("facts").textContent = message;
}

async function explain(text) {
  if (!model) return;
  const run = ++runs, line = normalizeLog(text, knowledge.names), prompt = [LOG, ...tokenizer.encode(line), SEP];
  document.querySelectorAll(".lines button").forEach((button) => button.setAttribute("aria-pressed", button.textContent === text));
  if (!line) return clear();
  if (prompt.length >= model.size)
    return clear(`Line too long: the model reads at most ${model.size} tokens, and this line has ${prompt.length}.`);
  clear();
  $("inside").hidden = false;
  $("read").append(...prompt.map((id) => chip(id)));
  $("explanation").className = "writing";

  const steps = [];
  let milliseconds = 0, drawn = performance.now();
  for (const writer = model.generate(prompt); ;) {
    const start = performance.now(), { done, value: step } = writer.next();
    milliseconds += performance.now() - start;
    if (done) break;
    if (step) {
      const number = steps.push(step) - 1;
      $("written").append(chip(step.token, () => select(step, number)));
      $("explanation").textContent = tokenizer.decode(steps.map(({ token }) => token));
    }
    if (performance.now() - drawn > 14) {
      await pause();
      if (run !== runs) return;
      drawn = performance.now();
    }
  }

  const explanation = $("explanation").textContent, warnings = warningsFor(text, explanation, knowledge);
  if (steps.at(-1).token !== END) warnings.unshift("Explanation cut off: the line is too long.");
  $("explanation").className = "";
  $("warnings").append(...warnings.map((warning) => element("li", {}, warning)));
  $("facts").textContent = `${prompt.length} tokens read and ${steps.length} written in ${(milliseconds / 1000).toFixed(1)} s`;
  showEvent(explanation);
  const digit = Math.max(0, steps.findIndex(({ token }) => /^\d$/.test(tokenizer.tokens[token])));
  select(steps[digit], digit);
}

function choose(text) {
  $("line").value = text;
  explain(text);
  document.querySelector(".answer").scrollIntoView({ block: "nearest" }); // on a phone it is below the lines
}

for (const [group, lines] of Object.entries(LINES))
  $(group).append(...lines.map((text) => element("button", { type: "button", disabled: true, onclick: () => choose(text) }, text)));
$("line").value = LINES.known[0];
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  explain($("line").value);
});
$("line").addEventListener("keydown", (event) => { // a log line has no line breaks, so Enter explains it
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  $("form").requestSubmit();
});

loadModel().then(() => {
  $("progress").hidden = true;
  document.querySelectorAll("button:disabled").forEach((button) => { button.disabled = false; });
  explain($("line").value);
}).catch((error) => {
  $("progress").hidden = true;
  $("facts").textContent = `The model could not be loaded (${error.message}). Reload the page to try again.`;
});
