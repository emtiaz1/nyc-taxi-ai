"""Answer cache + chart sampling. Small stuff, easy to break quietly."""
import pandas as pd
from features import (AnswerCache, answer_cache_key, chart_sample,
                      is_followup, normalize_question)
from viz.charts import auto_chart, box_plot, anomaly_scatter

def ans(seconds=12.5):
    return {"question": "q", "sql": "SELECT 1", "df": pd.DataFrame({"x": [1, 2]}),
            "answer": "ok", "provider": "Groq", "seconds": seconds, "retries": 0,
            "error": None, "note": "", "caption": ""}

def test_normalize_and_key():
    assert normalize_question("  Which Borough? ") == "which borough"
    assert normalize_question("কোন বরো?") == "কোন বরো"
    a = answer_cache_key("Which borough?", '{"pickup_borough": ["Queens", "Bronx"]}')
    b = answer_cache_key("which borough", '{"pickup_borough": ["Bronx", "Queens"]}')
    assert a == b                      # filter order does not matter
    assert a != answer_cache_key("Which borough?", '{"pickup_borough": ["Queens"]}')
    assert a != answer_cache_key("Which zone?", "")

def test_followup_detection():
    assert is_followup("show that by hour")
    assert is_followup("ওটা ঘণ্টা অনুযায়ী দেখাও")
    assert not is_followup("Which borough has the most trips?")
    assert not is_followup("top 10 zones by revenue, limit 10")

def test_cache_hit_copy_and_badge_fields():
    c = AnswerCache(max_items=2)
    key = answer_cache_key("q?", "")
    assert c.get(key) is None and c.misses == 1
    assert c.put(key, ans())
    hit = c.get(key)
    assert hit["cached"] is True and hit["seconds"] == 0
    assert hit["original_seconds"] == 12.5 and hit["cached_at"]
    hit["df"].loc[0, "x"] = 99          # mutating a hit must not poison cache
    assert c.get(key)["df"].iloc[0]["x"] == 1
    assert c.hits == 2

def test_cache_skips_errors_and_evicts():
    c = AnswerCache(max_items=2)
    bad = ans(); bad["error"] = "boom"
    assert c.put("bad", bad) is False
    assert c.put("none", {**ans(), "df": None}) is False
    for i in range(3): c.put(f"k{i}", ans())
    assert list(c.items) == ["k1", "k2"]   # oldest evicted
    c.clear(); assert not c.items and c.hits == 0

def test_chart_sample():
    df = pd.DataFrame({"x": range(10000)})
    assert len(chart_sample(df, 5000)) == 5000
    assert chart_sample(df, 5000)["x"].tolist() == chart_sample(df, 5000)["x"].tolist()
    small = df.head(10)
    assert chart_sample(small, 5000) is small

def test_auto_chart_samples_scatter_and_bars():
    df = pd.DataFrame({"a": range(5000), "b": range(5000)})
    fig = auto_chart(df, "scatter")
    assert len(fig.data[0].x) == 2000 and "sampled" in fig.layout.title.text
    bars = pd.DataFrame({"zone": [f"z{i}" for i in range(200)], "trips": range(200)})
    fig = auto_chart(bars, "bar")
    assert len(fig.data[0].x) == 50 and "top 50" in fig.layout.title.text
    line = pd.DataFrame({"pickup_hour": range(2000), "trips": range(2000)})
    fig = auto_chart(line, "line")
    assert len(fig.data[0].x) <= 500

def test_box_and_anomaly_display_sample():
    df = pd.DataFrame({"pickup_borough": ["Queens"] * 20000, "fare_amount": range(20000)})
    fig = box_plot(df)
    assert sum(len(t.y) for t in fig.data) == 8000
    anom = pd.DataFrame({"trip_distance": range(10000), "fare_amount": range(10000),
                         "pickup_zone": ["a"] * 10000, "dropoff_zone": ["b"] * 10000,
                         "duration_min": [5] * 10000, "flagged": [True] * 50 + [False] * 9950})
    fig = anomaly_scatter(anom)
    counts = {t.name: len(t.x) for t in fig.data}
    assert counts["Unusual"] == 50 and counts["Typical"] == 3000  # flagged never sampled away
