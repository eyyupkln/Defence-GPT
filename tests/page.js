// Explains log lines with the scripts of the web page. Reads a JSON list of lines and writes [text, level, warnings] for each.
const fs = require("fs"), path = require("path"), vm = require("vm");

const read = (name) => fs.readFileSync(path.join(__dirname, "../docs", name));
for (const name of ["normalize", "tokenizer", "model", "checks"]) vm.runInThisContext(read(`js/${name}.js`));

const data = JSON.parse(read("model/model.json")), knowledge = readNames(data), tokenizer = new Tokenizer(data);
const model = new TelemetryGPT(data.config, new Float32Array(new Uint8Array(read("model/weights.bin")).buffer));

const answers = JSON.parse(fs.readFileSync(0)).map((log) => {
  const prompt = [LOG, ...tokenizer.encode(normalizeLog(log, knowledge.names)), SEP];
  const text = tokenizer.decode([...model.generate(prompt)].filter(Boolean).map(({ token }) => token));
  return [text, eventsIn(text, knowledge).level ?? "", warningsFor(log, text, knowledge)];
});
process.stdout.write(JSON.stringify(answers));
