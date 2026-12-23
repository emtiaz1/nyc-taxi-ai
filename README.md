# NYC Taxi AI Analytics Platform

Ask questions about 4 million New York yellow taxi trips (October 2026) in English or Bangla, and get a checked SQL query, a chart, a short explanation and a report.

- **Live app:** https://nyc-taxi-ai.streamlit.app/
- **Course:** CSE638 Deep Learning, Daffodil International University (Teacher: Sadat Hasan)
- **Team:** Montakir Emtiaz Ahmed (262-25-017), Pulak Debnath (262-25-009), Golam Azam Chowdhury Taj (251-25-002)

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
| `eda.py` | Findings, cleaning steps, distributions and correlation on the Explore tab |
| `compare.py` | Compare two groups, route finder and the hourly map |
| `features.py` | Fare estimate, peak hour, what-if, answer cache |
| `benchmark/`, `scripts/` | LLM benchmark and all experiments |
| `tests/` | Automated tests |

## How 4 million rows fit

The month has 4.37 million rows, so nothing loads the whole file into pandas.

- The app opens the Parquet file as a DuckDB view. DuckDB reads it in blocks and applies the cleaning rules while it reads.
- The clean trips are kept in one compressed DuckDB table in memory, limited to 1.2 GB. This costs about 1 GB of memory and a slower start. In return a filtered query takes about 13 ms, because the file is not read again.
- Python only receives small results: totals, histograms, a row for each zone. Charts of single trips use a random sample of a few thousand rows, and the page says so.
- The models train on 150,000 sampled trips and are tested on 60,000. Anomaly detection uses up to 100,000 trips.

For comparison, only three columns of the same file take 87 MB in pandas, and a group-by there took 55 ms.

## Data cleaning

A trip is kept when it starts in October 2026, lasts 1 to 180 minutes, covers at least 0.1 mile, and has no negative fare or total. Shorter "trips" are meter errors: they produced costs like $10,000 per mile. A missing passenger count is filled with 1.

### Why duplicates and outliers stay

There are no exact duplicate rows in the raw file, so there is nothing to remove.

The IQR rule flags 4% to 9% of the trips. This is what they look like in the real data:

| Group | Trips | Airport trips | Speed 1 to 70 mph | Median miles | Share of revenue |
|---|---|---|---|---|---|
| All trips | 4,109,626 | 8.1% | 99.9% | 2.08 | 100% |
| Fare outliers | 241,969 | 70.1% | 99.8% | 16.72 | 17.5% |
| Distance outliers | 389,051 | 63.7% | 99.7% | 13.03 | 23.8% |
| Duration outliers | 174,169 | 66.6% | 99.7% | 15.63 | 11.9% |

Most of them are airport trips, and nearly all have a normal speed. They look like real long trips, not meter errors. Removing the distance outliers would hide almost a quarter of the revenue. The groups overlap. The app works out the same table under the Data quality card on the Overview tab.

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

The second command needs an LLM key and internet. It asks 10 questions (simple, filtered, time, ranking, follow-up, unanswerable and Bangla) and tests 20 informal phrasings. That is about 40 LLM requests. The last 10 phrasings were written after the prompt rules were finished and are scored apart, so the rules are not tested only on questions they were made for. `benchmark/questions.json` holds 15 questions for a longer run.

The same benchmark runs online: open the app with `?eval=1` and use the Evaluation box in the AI Assistant tab. It also measures model errors, query speed and storage, without using the LLM. A benchmark counts as an LLM result only when `llm_benchmark` is `true` in `benchmark/results/results.json`.

### Results

Run on the live app with the real October 2026 data. Model: `qwen/qwen3.8-27b` on Groq, which is the second backup. Every answer came from the model.

| Test | Result |
|---|---|
| Benchmark questions, answer matches a checked SQL query | 10 of 10 |
| Completeness of the written answers, rated by one team member | 4.7 of 5 on average |
| Informal phrasings, right columns used | 7 of 10 |
| Typical time per question | about 1 second |
| Trip time, neural network (average error) | 5.07 min, R2 0.64 |
| Trip time, simple median baseline (average error) | 5.72 min, R2 0.53 |
| Planted odd trips found in the top 1% | 100 of 100 |

In the three missed phrasings the model gave no SQL at all: tips at night, slowest traffic, and where JFK passengers go. Ten questions are a small test, so 10 of 10 does not mean the model is always right. Correct means the query result matches. The text can still slip: the first answer says the smaller boroughs together earned less than 1% of Manhattan's revenue, but it was about 1.1%.

The full answers and SQL are in `benchmark/results/`.

## Limits

- One month of yellow taxi data only. Cash tips are not recorded.
- Zones, not GPS points.
- Fare estimates cover standard-rate trips, not flat-rate JFK trips.
- Anomaly detection finds unusual trips, not fraud.
- The LLM can still misread a question, so the SQL is always shown.
