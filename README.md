# Defence-GPT: a small GPT that explains UAV telemetry logs in Turkish

[![Live demo](https://img.shields.io/badge/live%20demo-in%20your%20browser-1a5fb4)](https://eyyupkln.github.io/Defence-GPT/)
[![tests](https://github.com/eyyupkln/Defence-GPT/actions/workflows/tests.yml/badge.svg)](https://github.com/eyyupkln/Defence-GPT/actions/workflows/tests.yml)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model-ffd21e)](https://huggingface.co/eyyupkln/defence-gpt)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**English** · [Türkçe](README.tr.md)

UAVs report their state as short codes and numbers: `[BAT_CRIT] BAT_VOLT=9.2V | TS:14:45:22`. Defence-GPT turns such a
line into a clear Turkish sentence and keeps its numbers. It is a decoder-only Transformer with 4.3 million parameters,
**trained from scratch** with its own tokenizer in 14 minutes on a laptop GPU.

**[Try it in your browser](https://eyyupkln.github.io/Defence-GPT/)**: the page runs the model itself and shows which
tokens it reads and writes.

<p align="center"><a href="https://eyyupkln.github.io/Defence-GPT/"><img src="docs/preview.jpg" width="860" alt="The web page: a log line, its Turkish explanation with a severity level, and the tokens that the model read and wrote"></a></p>

- **Reads layouts it has never seen.** On eight log layouts that training never shows, **84.0%** of the explanations are
  exactly right. A rule-based parser gets 0% there.
- **Needs no server.** The model is a 17 MB file that runs in a browser tab or on an ordinary CPU, so no log line leaves
  the computer.
- **Checks its numbers.** An explanation with a number that is not in the log gets a warning.

## Examples

| Raw log | What the model writes | In English |
|---|---|---|
| `[BAT_CRIT] BAT_VOLT=9.2V \| TS:14:45:22` | Kritik batarya seviyesi: 9.2V. Araç bulunduğu yere acil iniş yapıyor. | Critical battery level: 9.2 V. The vehicle is making an emergency landing where it is. |
| `RPM=6100 BAT_VOLT=10.3V VIBE=72.5m/s/s`<br>(no event code: both faults are found from the values) | UYARI: Titreşim 72.5m/s². Pervane ve motor bağlantıları kontrol edilmeli. Batarya gerilimi 10.3V seviyesine indi; araç kalkış noktasına dönüyor. | WARNING: Vibration 72.5 m/s². The propeller and motor mounts should be checked. Battery voltage is down to 10.3 V; the vehicle is returning to its take-off point. |
| `battery voltage is 10.3 V; altitude is 140 m`<br>(a layout that training never shows) | UYARI: Batarya 10.3V. Düşük batarya güvenlik modu devrede, araç geri dönüyor. | WARNING: Battery 10.3 V. The low-battery failsafe is active, the vehicle is returning. |

## Results

An explanation counts only if it is word for word one of the valid ones, with the right numbers.

| Data | Lines | Rule-based parser | Defence-GPT |
|---|---:|---:|---:|
| Test split, in the formats of the training data | 5,268 | 100% | **99.5%** |
| Eight layouts never seen in training | 8 × 200 | 0% | **84.0%** |
| External test: ten new logging formats, known events | 46 | 0% | **56.5%** |
| External test: ArduPilot messages about a known event | 13 | 0% | **53.8%** |
| External test: other ArduPilot messages, right answer "unknown" | 180 | 100% | 80.6% |

The parser knows the limits that made the data, so it solves the test split but cannot read any other layout. I used the
results on the eight layouts to improve the training, so they are a development set. The external test was run only
once, with the final model.

**Limits**

- The training data is synthetic. It describes one small electric UAV with a 3S battery, 17 faults and warnings, and at
  most two events per line.
- Unfamiliar messages are the weakest point: 35 of the 180 unrelated ArduPilot messages were explained as an event.
- The warnings mark many doubtful explanations, but not every wrong one. Defence-GPT is a reading aid, not a safety
  system: the raw log stays the reference.

The [report](report/report.md) explains every step, with the full evaluation and the error analysis.

## Quick start

The [web page](https://eyyupkln.github.io/Defence-GPT/) needs no installation. The app in this repository explains many
lines at once with PyTorch. It needs Python 3.11 or newer and no GPU:

```bash
git clone https://github.com/eyyupkln/Defence-GPT.git
cd Defence-GPT
python -m venv .venv
.venv\Scripts\activate        # Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.app
```

The first start downloads the model from [Hugging Face](https://huggingface.co/eyyupkln/defence-gpt). Then open the
printed address, usually http://127.0.0.1:7860.

## How it works

1. **Data.** 17 faults and warnings are described by their limits and Turkish sentences
   ([`events.py`](src/events.py)). About half of the limits follow ArduPilot, the others are marked as assumptions.
   60,000 synthetic logs are made from them ([`generate_data.py`](src/generate_data.py)).
2. **Cleaning.** Typical collection errors are added on purpose, such as cut lines, broken Turkish letters and wrong
   labels ([`add_noise.py`](src/add_noise.py)), then repaired or removed in seven steps
   ([`clean_data.py`](src/clean_data.py)). Because the errors are known, the cleaning can be measured: 99.7% of its
   decisions are right.
3. **Split.** 55,023 records remain. Records with the same events and values always stay in the same split
   ([`split_data.py`](src/split_data.py)).
4. **Model.** The tokenizer ([`tokenizer.py`](src/tokenizer.py)) never merges digits, so numbers are copied digit by
   digit. The Transformer ([`model.py`](src/model.py)) has 4 layers, 4 heads and a context of 128 tokens. It learns
   `<LOG> log <SEP> explanation <END>`, and only the explanation counts in the loss.
5. **Training.** In every epoch about 60% of the logs are rewritten in random layouts ([`augment.py`](src/augment.py)).
   This raised the result on the eight unseen layouts from 55.9% to 84.0%.
6. **Demo.** The web page is plain JavaScript without a library ([`model.js`](docs/js/model.js)) and writes the same
   explanations as the PyTorch model. The local app ([`app.py`](app/app.py)) uses Gradio.

## Reproduce the results

```bash
python -m src.prepare_data      # make, clean and split the data: 30 seconds
python -m src.tokenizer         # train the tokenizer: 20 seconds
python -m src.train             # train the model: 14 minutes on an RTX 3050 Ti laptop GPU
python -m src.evaluate          # test split and baselines: 10 minutes on a CPU
python -m src.unseen_formats    # eight unseen layouts: 4 minutes on a CPU
python -m src.external_test     # external test: 25 seconds on a CPU
python -m src.export_web        # write the model for the web page
```

All scores are in [`results/`](results). The published model was trained with PyTorch 2.5.1; a new training with the
version in `requirements.txt` gave 81.8% instead of 84.0% on the eight layouts. The training can be skipped with the
published model:

```bash
hf download eyyupkln/defence-gpt model.pt tokenizer.json --local-dir checkpoints
```

To train on an NVIDIA GPU under Windows, install the CUDA build of PyTorch first:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

The tests need no GPU and no download: `pip install pytest`, then `pytest`. With Node.js installed, they also compare
the web page with the Python code.

## License

[MIT](LICENSE) for the code and the generated data. `data/external/ardupilot_messages.csv` and
`results/external_outputs.csv` contain messages from the [ArduPilot documentation](https://ardupilot.org/)
(© ArduPilot Dev Team) and stay under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
