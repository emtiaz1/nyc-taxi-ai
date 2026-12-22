"""Run real experiments (quality, query timing, models, anomalies, benchmark) -> results.json."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data_layer.core import ensure_data, connect, quality_report, filtered_aggregate
from ml.models import pair_median_distances, train_all, anomalies
from benchmark.run import run as run_benchmark, run_phrasings

if __name__ == "__main__":
    trip, zone, is_sample = ensure_data(); con = connect(trip, zone)
    out = {"is_sample": is_sample, "quality": quality_report(con)}
    times = []
    for i in range(20):
        _, s = filtered_aggregate(con, {"hour_range": (7,9)}, "pickup_borough"); times.append(s)
    out["query_seconds"] = {"median": float(np.median(times)), "p95": float(np.quantile(times, .95)), "runs": 20}
    # Load-format trade-off for the report (Task A4): time and memory on the same file.
    import pandas as pd
    t0 = time.perf_counter(); frame = pd.read_parquet(trip); load_s = time.perf_counter() - t0
    t0 = time.perf_counter(); frame[frame.tpep_pickup_datetime.dt.hour.between(7, 9)].groupby("PULocationID").total_amount.agg(["count", "sum", "mean", "min", "max"])
    size = con.execute("SELECT sum(memory_usage_bytes) FROM duckdb_memory()").fetchone()[0]
    out["storage"] = {"pandas_load_s": round(load_s, 2), "pandas_query_s": round(time.perf_counter() - t0, 3),
                      "pandas_memory_mb": round(frame.memory_usage(deep=True).sum() / 1e6),
                      "duckdb_memory_mb": round(size / 1e6), "parquet_file_mb": round(os.path.getsize(trip) / 1e6)}
    del frame; print("storage", out["storage"])
    print("quality", out["quality"], "query", out["query_seconds"])
    pair = pair_median_distances(con)
    metrics, bundle = train_all(con, pair)
    out["prediction"] = {"metrics": metrics, "importance": bundle["importance"],
                         "n_train": bundle["n_train"], "n_test": bundle["n_test"],
                         "split": "train Oct 1-20, test Oct 26-31 (time split, one seed)"}
    print("prediction", metrics)
    _, _, _, inj = anomalies(con)
    out["anomaly"] = inj; print("anomaly", inj)
    out["benchmark"] = run_benchmark(con); out["phrasings"] = run_phrasings(con)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump(out, open(os.path.join(root, "results.json"), "w"), indent=1, default=str)
    print("wrote results.json")
