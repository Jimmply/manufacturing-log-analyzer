# Manufacturing Log Analyzer

[![CI](https://github.com/Jimmply/manufacturing-log-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Jimmply/manufacturing-log-analyzer/actions/workflows/ci.yml)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-2a6db2)](https://mypy-lang.org/)

**LLM-powered diagnostics for laser cutting and welding machines, measured against a classical ML baseline.**

An end-to-end tool that combines traditional data science (time-series analysis, anomaly detection, feature engineering) with LLM-powered root cause analysis to transform raw machine logs into actionable maintenance recommendations.

Supports multiple LLM providers out of the box — including **free options** (Gemini, Groq, Ollama) — so you can run the full pipeline without spending anything.

Built with real-world manufacturing domain knowledge from analyzing 0.5–1 TB production datasets in laser cutting environments.

**Key result:** on a benchmark built so that no single field gives the answer away, a random forest that reads the same inputs as the LLM (sensors, error codes and operator notes) scores **83%** on held-out failure windows, against 20% for a majority guess. That is the bar an LLM has to beat to earn its cost. [Details below.](#ml-baseline-how-hard-is-this-data)

![Baseline accuracy by input and by sensor signal strength](docs/results.png)

---

## What It Does

1. **Generates realistic synthetic manufacturing logs** — sensor telemetry, error codes, operator notes with correlated failure patterns (thermal runaway, beam misalignment, gas system failures, etc.). No single field gives the failure type away: codes are shared and often missing, sensor signatures vary and overlap, notes are often vague or blank
2. **Classical analysis pipeline** — rolling statistics, Z-score anomaly detection, failure window clustering, feature extraction
3. **LLM-powered diagnosis** — sends the highest-priority failure windows (most severe, most events) to the LLM of your choice for root cause classification, severity assessment, and maintenance recommendations
4. **Fleet-level reporting** — aggregates findings across machines, flags repeat offenders and the dominant failure mode, prioritizes maintenance actions
5. **Accuracy scoring** — when logs carry a `failure_category` label (the synthetic data does), the LLM's classifications are scored against it, so you can compare providers and models with a number instead of a hunch
6. **Classical ML baseline** — a random forest on per-window sensor features, error codes and operator notes (TF-IDF), scored on the same windows as the LLM, so the LLM has a fair bar to beat
7. **Interactive dashboard** — Streamlit UI for exploring sensor trends, failure windows, and LLM analysis results

## Results at a Glance

Example run on a 2,000-row synthetic fleet log (`seed=42`, 5 machines over about 3 weeks):

| Metric | Value |
|---|---|
| Logs ingested | **2,000** rows across 5 machines (LC-01…03, WD-01…02) |
| Severity breakdown | INFO 48% · WARNING 24% · ERROR 20% · **CRITICAL 7%** |
| Failure categories modeled | **6** — Thermal, Optical, Pneumatic, Mechanical, Material, Electrical |
| Sensor anomaly flags (Z-score > 2.5 vs. prior 24h baseline) | **420** — 64% land on ERROR/CRITICAL rows, catching 50% of them |
| Failure windows found | **357** — clustered by machine + time proximity (42 with 3+ events) |
| Windows sent to the LLM | Top N by severity and size (`--max-windows`, default 10) |
| LLM providers supported | 5 — Gemini (free tier) · Groq (free tier) · Ollama (local) · Anthropic · OpenAI |

Each failure window is one LLM call, so the analyzer ranks them and spends the budget on CRITICAL, multi-event incidents first. The fleet-report step then aggregates those diagnoses into a prioritized maintenance list.

## ML Baseline: How Hard Is This Data?

An LLM's accuracy means little without a baseline. `python main.py baseline` turns each failure window into 26 numeric features (mean, min, max and largest anomaly Z-score per sensor, plus event count and duration) and trains a random forest on the earlier 70% of windows, then tests it on the later 30%. It needs no API key. `--with-codes` adds error code families, and `--with-notes` adds the operator notes as TF-IDF word and word-pair features (vocabulary learned from the training windows only). With both, the model sees the same inputs as the LLM.

### The data no longer gives the answer away

Earlier versions of the generator leaked the label. Each error code family belonged to one failure type (E-2xx was always THERMAL), and each failure type had its own sensor range, so a random forest scored 100% from either one alone. A high LLM score on that data proved nothing.

The default data is now built the way real shop logs look:

- **Error codes are shared.** A fault raises its own code 35% of the time, a code of a related failure type 20% (a thermal fault can trip a power alarm), a generic alarm (E-1xx) 25%, and no code 20%.
- **Sensor signatures vary.** Each fault event has its own strength (a developing fault in a burst starts weak and grows), a sensor named in a fault's signature moves in only 75% of events, and normal readings shift with the machine's calibration offset, the material (aluminium needs more power) and the time of day. Readings carry noise and the odd glitch.
- **Operator notes are less reliable.** For fault events, half the notes describe the real problem, 10% blame a related failure type, 20% are vague ("Alarm on the HMI. Reset it and kept running.") and 20% are blank.

`--legacy` gives the old easy data, exactly as before for the same seed.

### Results

The figure at the top of this page shows these tables; `docs/make_results_figure.py` redraws it.

Accuracy on held-out windows, mean of 5 seeds (0 to 4), 2,000 rows each. Guessing the most common category scores about 20%; chance over 6 categories is 17%.

| Data | Sensors only | Sensors + codes | Sensors + notes | **Sensors + codes + notes** |
|---|---|---|---|---|
| Legacy (`--legacy`) | 100% | 100% | 100% | 100% |
| **Default** | 75% | 77% | 81% | **83%** |

On their own, error codes score 42% and operator notes 56% (16% of windows have only blank notes).

The generator's `--signal` option scales how strongly faults show in the sensors (1.0 is the default, 0.0 makes fault readings look normal):

| `--signal` | Sensors only | Sensors + codes | Sensors + notes | Sensors + codes + notes |
|---|---|---|---|---|
| 1.0 (default) | 75% | 77% | 81% | **83%** |
| 0.5 | 65% | 71% | 75% | 78% |
| 0.3 | 49% | 57% | 67% | 71% |
| 0.2 | 40% | 54% | 64% | 70% |
| 0.1 | 25% | 45% | 58% | 66% |
| 0.0 | 17% | 41% | 58% | 65% |

What this shows:

- **The task is learnable but not trivial.** Sensors alone get 3 in 4 windows right.
- **The fair bar for the LLM is 83%, not 75%.** The LLM reads sensors, error codes and operator notes. A random forest given the same three inputs scores 83%, so an LLM below that is not earning its cost on this data.
- **Notes carry the most information after the sensors.** They add 6 points at full signal, and much more when the sensor signal is weak: at `--signal 0.1` they lift the model from 45% to 66%.
- **Codes help, but are not a lookup table.** Codes alone score 42%, about twice the majority guess.
- **Caveat on notes:** the synthetic notes come from a fixed set of phrases, so a word-count model finds them easily. Real operator notes have typos, shorthand and mixed languages, where an LLM should do better than TF-IDF. This benchmark can't show that yet.
- **Tests guard the leak.** `tests/test_baseline.py::TestLeakGuard` fails if a codes-only or sensors-only model gets too good on the default data, if any code family belongs to one failure type, or if `--legacy` stops reproducing the old data.

When logs carry labels, `analyze` also trains the baseline (sensors + codes + notes, the LLM's own inputs) on every window the LLM did not see and scores it on the windows the LLM did see. The report shows both numbers side by side.

```bash
python main.py generate -n 2000 -o data/logs.csv
python main.py baseline -i data/logs.csv                  # sensors only
python main.py baseline -i data/logs.csv --with-codes     # sensors + error codes
python main.py baseline -i data/logs.csv --with-codes --with-notes   # same inputs as the LLM
python main.py analyze  -i data/logs.csv -p groq          # LLM vs. baseline, same windows
python main.py generate -n 2000 --legacy -o data/old.csv  # the old, leaky data
```

## Architecture

```
Raw Logs → Parser (Pandas) → Feature Engineering → Anomaly Detection
                                                        ↓
                                              Failure Window Detection
                                                        ↓
                                     LLM Analysis (Gemini / Groq / Ollama / Claude / GPT)
                                                        ↓
                                        Diagnostic Report + Dashboard
```

## Quick Start

### 1. Install

```bash
git clone https://github.com/Jimmply/manufacturing-log-analyzer.git
cd manufacturing-log-analyzer
pip install -r requirements.txt
```

### 2. Set Up an LLM Provider (pick one; three are free)

**Option A: Google Gemini (easiest, free)**
```bash
pip install google-genai
# Get a free key (no credit card): https://aistudio.google.com/apikey
export GEMINI_API_KEY=AIza...
```

**Option B: Groq (free, fastest inference)**
```bash
pip install openai
# Get a free key: https://console.groq.com/keys
export GROQ_API_KEY=gsk_...
```

**Option C: Ollama (fully local, no API key)**
```bash
pip install openai
# Install Ollama: https://ollama.com
ollama pull llama3.1:8b
ollama serve  # keep running in another terminal
# Ollama on another host? export OLLAMA_BASE_URL=http://host:11434/v1
```

**Paid options:** set `ANTHROPIC_API_KEY` (Claude) or `OPENAI_API_KEY`, then pass `-p anthropic` or `-p openai`.

Default models: Gemini `gemini-3.8-flash`, Groq `llama-3.3-70b-versatile`, Ollama `llama3.1:8b`, Anthropic `claude-sonnet-5-5`, OpenAI `gpt-4o-mini`. Use `--model` (CLI) or the Model field (dashboard) to pick another one.

### 3. Run

**CLI — generate sample data and analyze:**
```bash
# With Gemini (default, free):
python main.py run --num-entries 2000 --max-windows 5

# With Groq (free):
python main.py run -n 2000 --max-windows 5 -p groq

# With Ollama (local):
python main.py run -n 2000 --max-windows 5 -p ollama
```

**CLI — analyze existing logs:**
```bash
python main.py analyze --input your_logs.csv --output reports/ -p gemini

# Different model:
python main.py analyze -i your_logs.csv -p groq --model llama-3.1-8b-instant
```

Each analysis writes three files to the output folder: `diagnostic_report.md` (the report), `diagnoses.json` (raw LLM results, patterns and accuracy) and `processed_logs.csv` (logs with features and anomaly flags).

**Web dashboard:**
```bash
streamlit run app.py
```

![Streamlit dashboard: severity by machine and failure categories](docs/dashboard.png)

## CLI Commands

| Command | Description | Example |
|---------|-------------|---------|
| `generate` | Create synthetic manufacturing logs | `python main.py generate -n 2000 -o data/logs.csv` |
| `analyze` | Run full analysis on existing data | `python main.py analyze -i data/logs.csv -o reports/` |
| `run` | Generate + analyze in one step | `python main.py run -n 2000 --max-windows 5` |
| `baseline` | Train and test the ML baseline (no API key) | `python main.py baseline -i data/logs.csv` |

`generate` and `run` take `--signal` (0 to 1, default 1.0) to make fault signatures weaker and the data harder, and `--legacy` for the old easy data.

## Input Format

The analyzer expects CSV files with these columns. `error_code` and `operator_notes` are optional (blank if missing). Missing required columns produce a clear error instead of a crash.

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime | Event timestamp |
| `machine_id` | string | Machine identifier (e.g., `LC-01`) |
| `severity` | string | `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `error_code` | string | Machine error code (e.g., `E-201`) |
| `laser_power_w` | float | Laser output power in watts |
| `temperature_c` | float | Operating temperature in Celsius |
| `gas_pressure_psi` | float | Assist gas pressure in PSI |
| `beam_alignment_mm` | float | Beam offset from center in mm |
| `feed_rate_mm_min` | float | Cutting feed rate in mm/min |
| `coolant_flow_lpm` | float | Coolant flow rate in liters/min |
| `operator_notes` | string | Free-text operator observations |
| `failure_category` | string | *Optional* ground-truth label (e.g. `THERMAL`), used only to score the LLM |

## How the LLM Analysis Works

The system doesn't just throw raw logs at an LLM. Instead, it follows a structured pipeline:

1. **Traditional parsing** validates the CSV, extracts time features, and computes a per-machine rolling baseline (previous 24h) for every sensor. The baseline excludes the reading being tested, so a spike can't hide inside its own average.
2. **Anomaly detection** flags readings more than 2.5 standard deviations from that baseline
3. **Failure window detection** clusters ERROR/CRITICAL events on the same machine within a configurable time gap
4. **Prioritization** ranks windows (CRITICAL first, then most events, then longest) so a limited LLM budget goes to the incidents that matter
5. **Context preparation** structures each window with sensor data, the sensors flagged as anomalous, error codes, and operator notes. Ground-truth labels are never sent to the model.
6. **LLM classification** asks the model to identify root causes, classify failure modes (THERMAL, OPTICAL, PNEUMATIC, MECHANICAL, MATERIAL, ELECTRICAL), assess severity, and recommend specific maintenance actions. JSON mode is requested where the provider supports it, responses are validated, and rate limits or transient errors are retried with backoff. A window that still fails is reported as failed instead of stopping the run.
7. **Fleet aggregation** sends the successful diagnoses back to the LLM for cross-machine pattern detection and maintenance prioritization, and scores the classifications against ground truth when labels exist, next to the ML baseline on the same windows

This hybrid approach means the LLM focuses on what it does best — interpreting unstructured operator notes and reasoning about complex multi-signal failure patterns — while the classical pipeline handles what it does best — statistical computation and anomaly detection.

## Failure Scenarios

The synthetic data generator models six realistic failure types:

| Scenario | Category | Key Signals |
|----------|----------|-------------|
| Thermal runaway | THERMAL | High temp, low coolant flow, power spikes |
| Beam misalignment | OPTICAL | High alignment offset, power drops |
| Gas system failure | PNEUMATIC | Low gas pressure, reduced feed rate |
| Mechanical wear | MECHANICAL | Feed rate drops, alignment drift |
| Material defect | MATERIAL | Power compensation, feed rate changes |
| Electrical fault | ELECTRICAL | Power loss, temperature drops |

Each scenario includes correlated sensor signatures and realistic operator notes written in natural shop-floor language. Related scenarios share symptoms and alarms (thermal and electrical, optical and mechanical, pneumatic and material), as they do on a real machine.

## Development

```bash
pip install -r requirements-dev.txt
pytest                      # all tests, with fake LLM backends
pytest --cov                # with a coverage report
ruff check . && ruff format --check .
mypy
pre-commit install          # optional: run ruff on every commit
```

The tests use fake LLM backends, so they need no API keys or provider SDKs. CI runs lint, format and type checks, and the tests with coverage on Python 3.10, 3.11 and 3.12, for every pull request.

## Tech Stack

- **Python** — Pandas, NumPy for data processing
- **scikit-learn** — random forest baseline with a chronological train/test split
- **LLM integration** — Provider-agnostic design supporting Gemini (free), Groq (free), Ollama (local), Anthropic, OpenAI
- **Streamlit + Plotly** — interactive dashboard
- **pytest, Ruff, mypy** — tests, lint and formatting, type checks (all in CI)

## Project Structure

```
manufacturing-log-analyzer/
├── main.py              # CLI entry point
├── app.py               # Streamlit dashboard
├── requirements.txt     # runtime dependencies
├── requirements-dev.txt # tests, lint, type checks
├── pyproject.toml       # Ruff, pytest, coverage and mypy settings
├── .env.example
├── docs/                # figures and the script that draws results.png
├── src/
│   ├── __init__.py
│   ├── generator.py     # Synthetic log generation
│   ├── parser.py        # Data parsing + feature engineering
│   ├── analyzer.py      # LLM providers, analysis, evaluation
│   ├── baseline.py      # Classical ML baseline (random forest)
│   └── report.py        # Markdown report generation
├── tests/
│   ├── test_parser.py           # Parsing, anomalies, prioritization
│   ├── test_analyzer.py         # LLM layer with fake backends
│   ├── test_baseline.py         # ML baseline, signal knob, label-leak guard
│   └── test_report_and_cli.py   # Report + end-to-end CLI run
└── data/                # Generated data (gitignored)
```

## License

[MIT](LICENSE)
