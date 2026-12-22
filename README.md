# NYC Taxi AI Analytics Platform

Ask questions about 4 million New York yellow taxi trips (October 2026) in English or Bangla, and get a checked SQL query, a chart, a short explanation and a report.

- **Live app:** https://nyc-taxi-ai.streamlit.app/
- **Course:** CSE638 Deep Learning, Daffodil International University (Teacher: Sadat Hasan)
- **Team:** Montakir Emtiaz Ahmed (262-25-017), Pulak Debnath (262-25-009)

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/emtiaz1/nyc-taxi-ai
cd nyc-taxi-ai
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads about 75 MB of trip data. Without internet the app shows a clearly labelled synthetic sample.

## LLM setup

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your keys, or set them as environment variables. Never commit the real file.

| Key | Use |
|---|---|
| `GEMINI_API_KEY` | Main model, `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Backup when Gemini fails: `openai/gpt-oss-120b`, then `qwen/qwen3.8-27b` |
| `GROQ_MODEL`, `GROQ_MODEL_2`, `GEMINI_MODEL` | Optional, to change the model |

Without a key, a labelled rule-based demo answers a few fixed questions. Those answers are not LLM results.

On Streamlit Cloud, put the same keys under **Settings > Secrets**.

## How it works

```mermaid
flowchart TD
    A[TLC Parquet file + zone table] --> B[DuckDB: clean, profile, lock file and network access]
    B --> C[Sidebar filters]
    C --> D[Overview and Explore charts]
    C --> E[Trip-time model and anomaly detection]
    Q[Question in English or Bangla] --> F[Phase 1: LLM writes SQL from schema, synonyms and last 5 turns]
    F --> G[SQL guard]
    G --> H[Phase 2: run on DuckDB, 5 second limit]
    H -- error, one retry --> F
    H --> I[Phase 3: LLM explains the result]
    I --> J[Chart, PDF, Word, Excel]
```

| Folder or file | What it does |
|---|---|
| `app.py` | Streamlit pages |
| `data_layer/` | Download, cleaning, quality report, schema, group-by queries |
| `llm/` | Prompt, LLM calls, SQL guard, memory |
| `viz/`, `reports/` | Charts; PDF, Word and Excel export |
| `ml/` | Trip-time models and Isolation Forest |
| `features.py` | Fare estimate, peak hour, A/B compare, what-if, answer cache |
| `benchmark/`, `scripts/` | LLM benchmark and all experiments |
| `tests/` | Automated tests |

## Data cleaning

A trip is kept when it starts in October 2026, lasts 1 to 180 minutes, covers at least 0.1 mile, and has no negative fare or total. Shorter "trips" are meter errors: they produced costs like $10,000 per mile. Duplicates and IQR outliers are counted and shown, not removed. A missing passenger count is filled with 1.

## Why generated SQL is safe to run

1. `sqlglot` parses the query. Only one `SELECT` is allowed, on the tables `trips` and `zones`, with an allowlist of functions and at most 1,000 rows.
2. DuckDB runs with `enable_external_access=false` and a locked configuration, so a query cannot read files or reach the network even if it passed step 1.
3. A query is stopped after 5 seconds.

The LLM never writes Python, so there is no `exec()`, import or operating system access to block.

## Tests and evaluation

```bash
USE_SAMPLE_DATA=1 python -m pytest -q
python benchmark/run.py
```

The second command needs an LLM key and internet. It asks 10 questions (simple, filtered, time, ranking, follow-up, unanswerable and Bangla) and tests 10 informal phrasings. That is about 30 LLM requests. `benchmark/questions.json` holds 15 questions for a longer run.

The same benchmark runs online: open the app with `?eval=1` and use the Evaluation box in the AI Assistant tab. It also measures model errors, query speed and storage, without using the LLM. A benchmark counts as an LLM result only when `llm_benchmark` is `true` in `benchmark/results/results.json`.

## Limits

- One month of yellow taxi data only. Cash tips are not recorded.
- Zones, not GPS points.
- Fare estimates cover standard-rate trips, not flat-rate JFK trips.
- Anomaly detection finds unusual trips, not fraud.
- The LLM can still misread a question, so the SQL is always shown.
