"""Checks for the points raised in the project review of 23 December."""
import pandas as pd, pytest
from data_layer.core import connect, make_sample, schema_dict
from llm import pipeline as L
from reports.export import result_chart
from viz.charts import auto_chart, chart_columns, chart_split, choose_chart

@pytest.fixture(scope="module")
def con():
    trip, zone, _ = make_sample(5000); return connect(trip, zone)

def test_prompt_says_rate_label_is_not_a_place(con):
    schema = schema_dict(con); text = L.system_prompt(schema)
    assert "NOT a place" in text and "'JFK Airport'" in text and "drop-off columns" in text
    assert all(c["description"] for c in schema["columns"])
    n = con.execute("SELECT count(DISTINCT pickup_time) FROM trips").fetchone()[0]
    assert next(c for c in schema["columns"] if c["column"] == "pickup_time")["unique"] == n

def test_raw_profile_counts_are_exact(con):
    got = con.execute("SELECT unique_values FROM raw_profile WHERE column_name = 'trip_distance'").fetchone()[0]
    assert 0 < got <= 5000 and got == int(got)

TIPS = pd.DataFrame({"pickup_borough": ["Queens", "Queens", "Bronx", "Bronx"], "part": ["Day", "Night"] * 2, "tip_rate": [.2, .3, .1, .2]})
def test_two_categories_give_a_grouped_bar():
    assert chart_split(TIPS) == ("pickup_borough", "part") and choose_chart(TIPS) == "bar"
    fig = auto_chart(TIPS); assert len(fig.data) == 2 and fig.layout.barmode == "group"
    assert chart_columns(TIPS, "bar") == ("pickup_borough", "tip_rate") and result_chart(TIPS, "pickup_borough", "tip_rate", "bar", by="part")[:4] == b"\x89PNG"
def test_yes_no_with_a_repeated_label_is_a_group():
    d = TIPS.assign(is_night=TIPS.part == "Night").drop(columns="part"); assert chart_split(d) == ("pickup_borough", "is_night") and len(auto_chart(d).data) == 2
def test_hour_and_borough_give_one_line_each():
    d = pd.DataFrame({"pickup_hour": [1, 2, 1, 2], "pickup_borough": ["Queens", "Queens", "Bronx", "Bronx"], "trips": [5, 6, 7, 8]})
    assert choose_chart(d) == "line" and len(auto_chart(d).data) == 2 and result_chart(d, "pickup_hour", "trips", "line", by="pickup_borough")[:4] == b"\x89PNG"
def test_plain_tables_are_not_split():
    assert chart_split(pd.DataFrame({"zone": ["A", "B", "C"], "borough": ["X", "X", "Y"], "trips": [1, 2, 3]})) is None
    assert chart_split(pd.DataFrame({"zone": ["A", "B", "C"], "trips": [1, 2, 3]})) is None

def test_memory_keeps_the_written_answer(con, monkeypatch):
    replies = iter([({"sql": "SELECT count(*) AS trips FROM trips"}, "Gemini"), ({"answer": "**There were 5,000 trips.**", "caption": "c"}, "Gemini")])
    monkeypatch.setattr(L, "has_key", lambda: True); monkeypatch.setattr(L, "_llm", lambda *a, **k: next(replies))
    m = L.Memory(); L.ask(con, schema_dict(con), "How many trips?", m); assert "Answer: **There were 5,000 trips.**" in m.context()

def test_numbers_are_rounded_before_the_model_sees_them():
    d = L._readable(pd.DataFrame({"tip": [0.27549, 0.2], "tiny": [0.00431, 0.001]})); assert d.tip[0] == 0.28 and d.tiny[0] == 0.0043

def test_all_trips_explained_in_one_request(monkeypatch):
    calls = []
    monkeypatch.setattr(L, "_llm", lambda p, u, *a: (calls.append(u), ({"trips": {"1": "Very high fare.", "2": "Very slow."}}, "Gemini"))[1])
    got, who = L.explain_trips(pd.DataFrame({"fare_amount": [300, 9]}, index=[1, 2]), {"fare_amount": 15}); assert got == {1: "Very high fare.", 2: "Very slow."} and len(calls) == 1 and who == "Gemini"

def test_benchmark_goes_on_after_a_stop_and_keeps_wrong_answers(con, monkeypatch, tmp_path):
    from benchmark import run as B
    asked = []
    def fake(c, s, q, *a, **k): asked.append(q); return {"sql": None, "df": None, "answer": "no", "error": None, "note": "", "provider": "Gemini", "retries": 0}
    monkeypatch.setattr(B, "_ask", fake); monkeypatch.setattr(B, "has_key", lambda: True); monkeypatch.setattr(B.json, "dump", lambda *a, **k: None)
    # Writes go to a temp folder, or this test would empty the real result files.
    monkeypatch.setattr(B, "open", lambda p, mode="r", **k: open(tmp_path / "out.json" if "w" in mode else p, mode, **k), raising=False)
    saved = {}; first = B.run(con, saved=saved); n = len(asked); again = B.run(con, saved=saved)
    assert n == 10 and len(asked) == 10 and first["results"] == again["results"] and not all(x["correct"] for x in again["results"])
    rows = B.run_phrasings(con, saved={}); assert len(rows) == 20 and rows[0]["reason"] == "no"
