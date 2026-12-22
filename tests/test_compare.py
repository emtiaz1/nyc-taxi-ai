"""Comparison, route and hourly map numbers must match the trips table."""
import numpy as np, pandas as pd, pytest
import compare as C
from data_layer.core import connect, make_sample

@pytest.fixture(scope="module")
def con():
    trip, zone, _ = make_sample(20000); return connect(trip, zone)

def test_groups_match_pandas_and_split_the_table(con):
    d = con.execute("SELECT is_weekend, fare_amount, pickup_date FROM trips").fetchdf()
    a, b = [C.group_numbers(con, "TRUE", [], "daytype", g) for g in ("Weekday", "Weekend")]
    assert a["trips"] + b["trips"] == len(d)
    w = d[d.is_weekend]; assert abs(b["fare"] - w.fare_amount.mean()) < 1e-6 and abs(b["per_day"] - len(w) / w.pickup_date.nunique()) < 1e-6
    parts = [C.group_numbers(con, "TRUE", [], "time", g)["trips"] for g in C.FIXED["time"]]; assert sum(parts) == len(d)

def test_difference_and_words():
    base = {k: 10.0 for k in C.MEASURES} | {f"sd_{k}": 2.0 for k, m in C.MEASURES.items() if m[3]} | {"trips": 100}
    t = C.compare({**base, "fare": 12.0}, base).set_index("key")
    assert t.loc["fare", "diff"] == pytest.approx(20) and t.loc["fare", "d"] == pytest.approx(1.0) and t.loc["fare", "t"] == pytest.approx(7.0711, abs=1e-3)
    text = C.summary(t.reset_index(), "Queens", "Bronx")
    assert text[0].startswith("Average fare: Queens is 20.0% higher than Bronx") and text[1].startswith("About the same")
    assert "3.0 times as much" in C.summary(C.compare({**base, "fare": 30.0}, base), "Queens", "Bronx")[0]
    assert C.size_word(1.0) == "large" and C.size_word(0.1) == "very small"

def test_every_kind_runs_with_filters(con):
    where, params = "pickup_hour BETWEEN ? AND ?", [6, 20]
    for kind in C.KINDS:
        a, b = (("2026-10-01", "2026-10-10"), ("2026-10-11", "2026-10-20")) if kind == "dates" else C.choices(con, where, params, kind)[:2]
        t = C.compare(C.group_numbers(con, where, params, kind, a), C.group_numbers(con, where, params, kind, b))
        assert C.difference_chart(t, "A", "B").data and sum(C.hour_share(con, where, params, kind, a)) == pytest.approx(100)

def test_route_matches_pandas(con):
    start = C.choices(con, "TRUE", [], "zone")[0]; end = C.destinations(con, "TRUE", [], start)["dropoff_zone"][0]
    s, h = C.route(con, "TRUE", [], start, end)
    d = con.execute("SELECT duration_min FROM trips WHERE pickup_zone = ? AND dropoff_zone = ?", [start, end]).fetchdf()
    assert s["trips"] == len(d) and s["minutes"] == pytest.approx(d.duration_min.median())

def test_hourly_map_has_a_frame_per_hour_with_all_zones(con):
    grid, names = C.busy_zones(con, "TRUE", [])
    assert grid.to_numpy().sum() * 31 == pytest.approx(con.execute("SELECT count(*) FROM trips").fetchone()[0])
    fig = C.busy_map(grid, names, {"type": "FeatureCollection", "features": []}, start=8)
    assert len(fig.frames) == 24 and all(len(f.data[0].z) == len(grid) for f in fig.frames) and fig.layout.sliders[0].active == 8
