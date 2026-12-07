# 🔧 Manufacturing Log Analyzer

**LLM-powered diagnostics for laser cutting & welding environments.**

An end-to-end tool that combines traditional data science (time-series analysis, anomaly detection, feature engineering) with LLM-powered root cause analysis to transform raw machine logs into actionable maintenance recommendations.

Supports multiple LLM providers out of the box — including **free options** (Gemini, Groq, Ollama) — so you can run the full pipeline without spending anything.

Built with real-world manufacturing domain knowledge from analyzing 0.5–1 TB production datasets in laser cutting environments.

---

## What It Does

1. **Generates realistic synthetic manufacturing logs** — sensor telemetry, error codes, operator notes with correlated failure patterns (thermal runaway, beam misalignment, gas system failures, etc.)
2. **Classical analysis pipeline** — rolling statistics, Z-score anomaly detection, failure window clustering, feature extraction
3. **LLM-powered diagnosis** — sends the highest-priority failure windows (most severe, most events) to the LLM of your choice for root cause classification, severity assessment, and maintenance recommendations
4. **Fleet-level reporting** — aggregates findings across machines, flags repeat offenders and the dominant failure mode, prioritizes maintenance actions
5. **Accuracy scoring** — when logs carry a `failure_category` label (the synthetic data does), the LLM's classifications are scored against it, so you can compare providers and models with a number instead of a hunch
6. **Classical ML baseline** — a random forest trained on per-window sensor features, scored on the same windows as the LLM, so the LLM has a bar to beat
7. **Interactive dashboard** — Streamlit UI for exploring sensor trends, failure windows, and LLM analysis results

## Results at a Glance

Example run on a 2,000-row synthetic fleet log (`seed=42`, 5 machines over about 3 weeks):

| Metric | Value |
|---|---|
| Logs ingested | **2,000** rows across 5 machines (LC-01…03, WD-01…02) |
| Severity breakdown | INFO 45% · WARNING 26% · ERROR 21% · **CRITICAL 7%** |
| Failure categories modeled | **6** — Thermal, Optical, Pneumatic, Mechanical, Material, Electrical |
| Sensor anomaly flags (Z-score > 2.5 vs. prior 24h baseline) | **402** — 81% land on ERROR/CRITICAL rows, catching 57% of them |
| Failure windows found | **355** — clustered by machine + time proximity (59 with 3+ events) |
| Windows sent to the LLM | Top N by severity and size (`--max-windows`, default 10) |
| LLM providers supported | 5 — Gemini (free tier) · Groq (free tier) · Ollama (local) · Anthropic · OpenAI |

Each failure window is one LLM call, so the analyzer ranks them and spends the budget on CRITICAL, multi-event incidents first. The fleet-report step then aggregates those diagnoses into a prioritized maintenance list.

## ML Baseline: How Hard Is This Data?

An LLM's accuracy means little without a baseline. `python main.py baseline` turns each failure window into 26 numeric features (mean, min, max and largest anomaly Z-score per sensor, plus event count and duration) and trains a random forest on the earlier 70% of windows, then tests it on the later 30%. It needs no API key.

The generator's `--signal` option sets how strongly a fault shows in the sensors: 1.0 is the default data, 0.0 makes fault readings look normal. Accuracy on held-out windows, mean of 5 seeds, 2,000 rows each:

| `--signal` | Sensors only | Sensors + error codes |
|---|---|---|
| 1.0 (default) | **100%** | 100% |
| 0.5 | 98% | 100% |
| 0.3 | 91% | 100% |
| 0.2 | 78% | 100% |
| 0.1 | 51% | 100% |
| 0.0 | 18% (chance is 17%) | 100% |

Guessing the most common category scores 10 to 14%.

What this shows:

- **The default data is easy.** Each failure type has its own sensor signature, so sensor statistics alone classify every held-out window. A high LLM accuracy on the default data is expected, not impressive.
- **Error codes give the answer away.** In the synthetic data each error code family maps to one category (E-2xx is always THERMAL), so any model that sees codes scores 100%. The baseline leaves codes out unless you pass `--with-codes`. Real logs are messier, so do not expect this there.
- **Use a lower signal to compare models.** At `--signal 0.2` the sensors-only model drops to about 78%, which leaves room for the LLM to show what it gets from operator notes and reasoning.

When logs carry labels, `analyze` also trains the baseline on every window the LLM did not see and scores it on the windows the LLM did see. The report shows both numbers side by side.

```bash
python main.py generate -n 2000 --signal 0.2 -o data/hard_logs.csv
python main.py baseline -i data/hard_logs.csv               # sensors only
python main.py baseline -i data/hard_logs.csv --with-codes  # shows the code leak
python main.py analyze  -i data/hard_logs.csv -p groq       # LLM vs. baseline, same windows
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

### 2. Set Up an LLM Provider (pick one — all free options work great)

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

## CLI Commands

| Command | Description | Example |
|---------|-------------|---------|
| `generate` | Create synthetic manufacturing logs | `python main.py generate -n 2000 -o data/logs.csv` |
| `analyze` | Run full analysis on existing data | `python main.py analyze -i data/logs.csv -o reports/` |
| `run` | Generate + analyze in one step | `python main.py run -n 2000 --max-windows 5` |
| `baseline` | Train and test the ML baseline (no API key) | `python main.py baseline -i data/logs.csv` |

`generate` and `run` take `--signal` (0 to 1, default 1.0) to make fault signatures weaker and the data harder.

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

Each scenario includes correlated sensor signatures and realistic operator notes written in natural shop-floor language.

## Tests

```bash
pytest tests/ -v
```

The tests use fake LLM backends, so they need no API keys or provider SDKs (just pandas, numpy, scikit-learn and pytest).

## Tech Stack

- **Python** — Pandas, NumPy for data processing
- **scikit-learn** — random forest baseline with a chronological train/test split
- **LLM integration** — Provider-agnostic design supporting Gemini (free), Groq (free), Ollama (local), Anthropic, OpenAI
- **Streamlit + Plotly** — interactive dashboard
- **pytest** — testing

## Project Structure

```
manufacturing-log-analyzer/
├── main.py              # CLI entry point
├── app.py               # Streamlit dashboard
├── requirements.txt
├── .env.example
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
│   ├── test_baseline.py         # ML baseline + generator signal knob
│   └── test_report_and_cli.py   # Report + end-to-end CLI run
└── data/                # Generated data (gitignored)
```

## License

MIT
