# Project Proposal: Defence-GPT

**Student:** Eyyüp Kalan
**Course:** CIF425 · Checkpoint 1 (27 November 2026)

## 1. Problem

Unmanned aerial vehicles (UAVs) and other defence systems continuously produce telemetry logs while they
operate. These logs consist of short error codes, sensor names, numeric values, addresses and timestamps:

```
[BAT_CRIT] BAT_VOLT=9.2V | ADDR:0x1A2B3C | TS:14:45:22
```

Reading these lines and working out what they mean takes experience. Interpreting hundreds of lines one by
one during a mission or a busy maintenance session is slow and error-prone. The goal of this project is a
language model that turns a raw log into a clear **Turkish** explanation while preserving its numeric values:

```
⚠️ BATARYA KRİTİK: Gerilim 9.2V seviyesine düştü. Sistem acil iniş protokolünü (RTH) başlattı.
```

**Task type:** text generation (conditional generation / structured data-to-text, "log-to-text").

**Why a language model?** A rule-based translator only recognises predefined formats. It breaks when the
order of fields changes, a field is missing, a line contains several sensors, or spelling differs. A
language model can be more robust to this variation and can produce the explanation in natural language. A
rule-based translator will be used as a **baseline** to measure whether the model actually adds value.

## 2. Target Users

- **UAV / defence system operators:** to understand incoming warnings quickly during a mission.
- **Maintenance and test technicians:** to find faults quickly when reviewing post-flight logs.
- **Personnel in training:** to learn what the error codes mean.

## 3. Data

### 3.1 Main data source: my own telemetry dataset

Real military telemetry is classified and not publicly available, so the main dataset is produced by a data
generation script that I write myself. Sensor types, value ranges and fault scenarios are modelled on
realistic UAV telemetry (battery, temperature, altitude, GPS, signal strength, motor, etc.).

The dataset of the previous version (7 event types, a single explanation template per event) is not
challenging or realistic enough for this course, so it will be extended as follows:

- **More event types**, plus **compound logs** with several sensor values on one line.
- **Several explanations (paraphrases)** per event type, so that the model has to learn the meaning instead of
  memorising one sentence.
- **Realistic noise:** missing fields, different field orders, case and unit spelling variations, corrupted
  or truncated lines, duplicate records.
- A **cleaning and normalisation pipeline**, documented step by step, that removes this noise: duplicate
  removal, filtering of corrupted lines, unit and format normalisation, Turkish character checks.
- A **leakage-free train / validation / test split**: the same log text never appears in more than one split.

**Licence:** the dataset and the code that generates it are entirely my own and are shared under the MIT
licence together with the project code. The data contains no personal data (no KVKK concerns).

### 3.2 External test data

To check whether the model merely memorises my own generator, a test set **independent** of the training
data will be prepared:

- A separately prepared, hand-labelled test set with **log formats and templates never used in training**.
- Hand-labelled examples adapted from real error and warning message formats in the documentation of the
  open-source ArduPilot autopilot ([ardupilot.org](https://ardupilot.org/)). ArduPilot wiki content is
  licensed under **CC BY-SA 3.0**; test data adapted from it will credit the source and be shared under the
  same licence.

The external test results will be compared with the results on my own test split, and the difference will be
explained in the report.

## 4. Model

The model architecture was already designed and tested in the previous version of the project and is kept:

| Component | Choice |
|---|---|
| Type | Decoder-only Transformer (GPT-style), **trained from scratch** |
| Parameters | ~5.2M (all weights are trained) |
| Layers / attention heads | 4 / 4 |
| Embedding size | 256 (feed-forward 1,024) |
| Context window | 128 tokens |
| Positional encoding | Learned positional embeddings |
| Normalisation / activation | Pre-LayerNorm / GELU |
| Dropout | 0.1 |
| Tokenizer | My own BPE tokenizer, vocabulary size 4,000 |
| Optimiser | AdamW (learning rate 3e-4) with cosine annealing schedule, gradient clipping at 1.0 |
| Input format | `<LOG> raw_log <SEP> explanation <END>`; loss on next-token prediction |

**Why from scratch?** The input is a narrow, domain-specific mix of codes, units and numbers, and the output
follows a limited Turkish vocabulary. A small model trained from scratch is enough for this domain, trains on
a laptop GPU, and runs quickly on a CPU in the app. The tokenizer is trained on this domain, so codes such as
`BAT_VOLT` or `RSSI` are not split into meaningless pieces.

Since the dataset will grow (more event types, paraphrases, compound logs), small adjustments such as the
vocabulary size or the context window may be needed; any change will be justified in the report.

**Evaluation:** BLEU / chrF, exact match, numeric value accuracy (whether the values in the log are copied
correctly into the explanation) and event type accuracy. The results will be compared with a rule-based
baseline, and an error analysis will be done on the model's wrong outputs.

**Model weights** will be published on the Hugging Face Hub.

## 5. Application

A **Gradio web app** where the user pastes a raw log line (or several lines) and sees its Turkish
explanation. The app downloads the trained model from the Hugging Face Hub and runs it on the CPU.

## 6. Note on Previous Work

I developed the first version of this project as a personal project in September 2026
([Defence-GPT](https://github.com/eyyupkln/Defence-GPT), now private). The instructor approved its use in this
course. In this repository the project will be restructured step by step to meet the course requirements, and
extended with the larger dataset, cleaning pipeline, baseline, external test and application described above.

## 7. Timeline

| Checkpoint | Date | Plan |
|---|---|---|
| 1 | 27 November | Repository, README skeleton, this proposal |
| 2 | 4 December | Extended data generation, cleaning pipeline, leakage-free split, data sample and statistics |
| 3 | 11 December | Tokenizer, model and training code, first trained model, metrics and baseline in `results/` |
| Final | 18 December | Gradio app, external data test, error analysis, report, complete README |
