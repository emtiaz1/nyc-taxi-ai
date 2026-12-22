"""Run every experiment and write the result files the app and report use.

Local:  python scripts/run_experiments.py     (needs GROQ_API_KEY for the LLM part)
Online: open the app with ?eval=1 and use the Evaluation box in the AI tab.
"""
import io, json, os, sys, time, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from data_layer.core import ensure_data, connect, quality_report, filtered_aggregate, schema_dict
from ml.models import pair_median_distances, train_all, anomalies
from benchmark.run import run as run_benchmark, run_phrasings

STORAGE_COLS = ["tpep_pickup_datetime", "PULocationID", "total_amount"]

def storage_numbers(con, trip):
    """Same question in pandas and DuckDB: time against memory. pandas gets
    only the 3 columns it needs, so this also fits on the small cloud machine."""
    t0 = time.perf_counter(); frame = pd.read_parquet(trip, columns=STORAGE_COLS); load = time.perf_counter() - t0
    t0 = time.perf_counter()
    frame[frame.tpep_pickup_datetime.dt.hour.between(7, 9)].groupby("PULocationID").total_amount.agg(["count", "sum", "mean", "min", "max"])
    query = time.perf_counter() - t0
    size = con.execute("SELECT sum(memory_usage_bytes) FROM duckdb_memory()").fetchone()[0]
    return {"pandas_columns": len(STORAGE_COLS), "pandas_load_s": round(load, 2), "pandas_query_s": round(query, 3),
            "pandas_memory_mb": round(frame.memory_usage(deep=True).sum() / 1e6),
            "duckdb_columns": len(con.execute("DESCRIBE trips").fetchall()),
            "duckdb_memory_mb": round(size / 1e6), "parquet_file_mb": round(os.path.getsize(trip) / 1e6)}

def collect(con, trip, is_sample, pause=8, progress=print):
    """Everything in one dict, measured on the data loaded right now."""
    out = {"is_sample": is_sample, "quality": quality_report(con)}
    times = [filtered_aggregate(con, {"hour_range": (7, 9)}, "pickup_borough")[1] for _ in range(20)]
    out["query_seconds"] = {"median": float(np.median(times)), "p95": float(np.quantile(times, .95)), "runs": 20}
    progress("Storage comparison"); out["storage"] = storage_numbers(con, trip)
    progress("Training models")
    metrics, bundle = train_all(con, pair_median_distances(con))
    out["prediction"] = {"metrics": metrics, "importance": bundle["importance"],
                         "n_train": bundle["n_train"], "n_test": bundle["n_test"],
                         "split": "train Oct 1-20, test Oct 26-31 (time split, one seed)"}
    progress("Anomaly test"); out["anomaly"] = anomalies(con)[3]
    out["benchmark"] = run_benchmark(con, pause, progress)
    out["phrasings"] = run_phrasings(con, pause, progress)
    return out

def result_files(con, out):
    """Repo path -> JSON text, for the five files that hold results."""
    dump = lambda x: json.dumps(x, indent=1, default=str, ensure_ascii=False)
    files = {"results.json": dump(out), "quality.json": dump({**out["quality"], "is_sample": out["is_sample"]}),
             "schema.json": dump(schema_dict(con)), "benchmark/results/results.json": dump(out["benchmark"])}
    if out["phrasings"]: files["benchmark/results/phrasings.json"] = dump(out["phrasings"])
    return files

def results_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in files.items(): z.writestr(path, text)
    return buf.getvalue()

if __name__ == "__main__":
    trip, zone, is_sample = ensure_data(); con = connect(trip, zone)
    for path, text in result_files(con, collect(con, trip, is_sample)).items():
        os.makedirs(os.path.dirname(os.path.join(ROOT, path)), exist_ok=True)
        with open(os.path.join(ROOT, path), "w", encoding="utf-8") as f: f.write(text)
        print("wrote", path)
