"""EDA numbers must match the trips table, and the cleaning steps must end at the clean count."""
import numpy as np, pandas as pd, pytest
import eda
from data_layer.core import cleaning_steps, connect, make_sample, quality_report
from viz.charts import MAP_VIEWS, zone_map_dark

@pytest.fixture(scope="module")
def con(tmp_path_factory):
    trip, zone, _ = make_sample(5000)
    df = pd.read_parquet(trip); bad = df.head(4).copy()
    bad.loc[bad.index[0], "tpep_pickup_datetime"] = pd.Timestamp("2026-09-30 10:00")
    bad.loc[bad.index[1], "tpep_dropoff_datetime"] = bad.loc[bad.index[1], "tpep_pickup_datetime"]
    bad.loc[bad.index[2], "fare_amount"] = -5.0
    bad.loc[bad.index[3], "trip_distance"] = 0.01
    path = str(tmp_path_factory.mktemp("e") / "t.parquet"); pd.concat([df, bad]).to_parquet(path, index=False)
    return connect(path, zone)

def test_cleaning_steps_end_at_the_clean_count(con):
    s, q = cleaning_steps(con), quality_report(con)
    assert s["left"].iloc[0] == q["raw"] and s["left"].iloc[-1] == q["clean"]
    assert s["removed"].tolist() == [0, 1, 1, 1, 1] and s["removed"].sum() == q["removed"]

@pytest.mark.parametrize("col", list(eda.MEASURES))
def test_distribution_counts_every_trip_up_to_p99(con, col):
    s, h, _ = eda.distribution(con, "TRUE", [], col)
    n = con.execute(f"SELECT count(*) FROM trips WHERE {col} <= {float(s['p99'])}").fetchone()[0]
    assert h["trips"].sum() == n and s["low"] <= s["median"] <= s["high"]

def test_correlation_matches_pandas(con):
    m = eda.correlation(con, "TRUE", [])
    want = con.execute("SELECT fare_amount, trip_distance FROM trips").fetchdf().corr().iloc[0, 1]
    assert abs(m.loc["fare_amount", "trip_distance"] - want) < 1e-6 and np.allclose(m, m.T)

def test_findings_follow_the_filters_and_survive_narrow_ones(con):
    keys = [f[0] for f in eda.findings(con, "TRUE", [])]
    assert {"Top 10 zones", "Slowest hour", "Weekend vs weekday", "Best tips"} <= set(keys)
    narrow = eda.findings(con, "pickup_date = ? AND pickup_hour = ?", ["2026-10-05", 3])
    assert "Weekend vs weekday" not in [f[0] for f in narrow] and all(len(f) == 4 for f in narrow)

def test_dark_map_marks_the_top_five_zones():
    df = pd.DataFrame({"zone_id": range(1, 9), "pickup_zone": list("ABCDEFGH"), "trips": [1, 10, 100, 1000, 5, 7, 9, 20000], "avg_total": 20.0, "median_duration": 10.0})
    for view in MAP_VIEWS:
        t = zone_map_dark(df, {"type": "FeatureCollection", "features": []}, "trips", view)
        assert t.layout.map.style == "carto-darkmatter" and list(t.data[0].marker.line.width).count(3) == 5
        assert max(t.data[0].z) == pytest.approx(np.log10(20000))
    assert zone_map_dark(df, {"type": "FeatureCollection", "features": []}, "avg_total").data
