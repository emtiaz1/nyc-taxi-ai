"""Fixes from the project evaluation: cleaning, per-mile, charts, peak, Excel."""
import io
import pandas as pd, pytest
from data_layer.core import connect, make_sample, outlier_check, quality_report
from features import fare_line_sql, per_day, peak_cell, short_number
from reports.export import make_xlsx
from viz.charts import auto_chart, choose_chart, chart_columns, day_names

@pytest.fixture(scope="module")
def con(tmp_path_factory):
    """Sample trips plus three meter errors that must not survive cleaning."""
    trip, zone, _ = make_sample(4000)
    df = pd.read_parquet(trip); bad = df.head(3).copy()
    bad["trip_distance"] = [0.01, 0.02, 3.0]; bad["total_amount"] = 100.0
    bad["tpep_dropoff_datetime"] = bad["tpep_pickup_datetime"] + pd.to_timedelta([10, 10, 0.1], unit="m")
    path = str(tmp_path_factory.mktemp("d") / "t.parquet"); pd.concat([df, bad]).to_parquet(path, index=False)
    return connect(path, zone)

def test_meter_errors_are_removed_and_counted(con):
    low = con.execute("SELECT min(trip_distance), min(duration_min), max(fare_per_mile) FROM trips").fetchone()
    assert low[0] >= 0.1 and low[1] >= 1 and low[2] < 1000
    q = quality_report(con); assert q["bad_distance"] == 2 and q["bad_duration"] >= 1

def test_fare_line_finds_the_real_rate(con):
    # make_sample builds fares as 3.0 + 2.8 x miles
    r = con.execute(fare_line_sql("TRUE"), [0, 23]).fetchdf().iloc[0]
    assert abs(r["per_mile"] - 2.8) < 0.1 and abs(r["base"] - 3.0) < 0.3 and 1 < r["error"] < 2

def test_peak_is_per_day_not_per_month():
    dates = pd.date_range("2026-10-01", "2026-10-31")            # 5 Thursdays, 4 Tuesdays
    heat = pd.DataFrame({"weekday": [3, 1], "pickup_hour": [21, 20], "trips": [500, 480]})
    assert peak_cell(per_day(heat, dates)) == {"weekday": 1, "hour": 20, "trips": 120}

def test_chart_shows_what_was_asked():
    tips = pd.DataFrame({"pickup_zone": ["A", "B"], "trip_count": [900, 800], "avg_card_tip_pct": [.27, .26]})
    ask = "Which zones have the highest average card tip percentage, with at least 1000 trips?"
    assert chart_columns(tips, "bar", ask) == ("pickup_zone", "avg_card_tip_pct")
    assert chart_columns(tips, "bar", ask, "trip_count")[1] == "trip_count"          # the LLM's choice wins
    assert chart_columns(tips, "bar", ask, "not_a_column")[1] == "avg_card_tip_pct"  # unless it does not exist
    assert chart_columns(tips, "bar", "What are the busiest zones?")[1] == "trip_count"

def test_one_row_is_not_a_chart():
    assert choose_chart(pd.DataFrame({"weekday": [6], "avg_fare": [23.6]})) == "table"

def test_flag_beside_a_label_still_charts():
    df = pd.DataFrame({"zone": ["A", "B"], "avg_fare": [15.0, 16.0], "is_cheapest": [True, False]})
    assert choose_chart(df) == "bar"

def test_weekdays_get_names_in_order():
    df = pd.DataFrame({"weekday": [6, 0, 3], "avg_fare": [23.6, 22.0, 22.5]})
    assert list(auto_chart(df).data[0].x) == ["Mon", "Thu", "Sun"]
    assert list(day_names(df)["weekday"]) == ["Sun", "Mon", "Thu"]

def test_excel_opens_again():
    out = pd.read_excel(io.BytesIO(make_xlsx({"Result": pd.DataFrame({"a": [1, 2]})})), sheet_name="Result")
    assert out["a"].tolist() == [1, 2]

def test_short_number():
    assert [short_number(x) for x in (4143210, 345155, 875)] == ["4.14M", "345.2K", "875"]

def test_report_benchmark_has_ten_questions_of_many_kinds():
    import json, os
    from benchmark import run as B
    here = os.path.dirname(B.__file__)
    load = lambda f: json.load(open(os.path.join(here, f), encoding="utf-8"))
    kinds = [q["type"] for q in load("questions.json") if q["id"] in B.REPORT_IDS]
    assert len(kinds) == 10 and len(set(kinds)) >= 6 and len(load("phrasings.json")) == 20 and sum(p.get("new", False) for p in load("phrasings.json")) == 10

def test_rate_limit_waits_then_stops_without_a_score(monkeypatch):
    from benchmark import run as B
    ok, busy = {"error": None, "note": ""}, {"error": "Gemini: HTTP 429", "note": ""}
    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    replies = iter([busy, ok]); monkeypatch.setattr(B, "ask", lambda *a, **k: next(replies))
    assert B._ask(progress=lambda m: None) is ok
    for error in ("Gemini: HTTP 429", "Gemini: timed out", "Gemini: no Gemini key"):
        monkeypatch.setattr(B, "ask", lambda *a, **k: {"error": error, "note": ""})
        with pytest.raises(B.RateLimited): B._ask(progress=lambda m: None)
    wrong = {"error": "Query failed: column nope not found", "note": ""}      # a real mistake still counts
    monkeypatch.setattr(B, "ask", lambda *a, **k: wrong); assert B._ask() is wrong

def test_pdf_joins_bangla_letters_and_keeps_english():
    from reportlab.pdfbase.ttfonts import shapeStr
    from reportlab.pdfbase import pdfmetrics
    from reports.export import _pdf_styles, _rich
    style = _pdf_styles()["Normal"]; font = pdfmetrics.getFont(style.fontName)
    assert style.shaping and font.shapable          # needs uharfbuzz
    assert all(ord(c) in font.face.charToGlyph for c in "AZaz09$&কখড়০৯")
    word = "\u0995\u09cd\u09b7"                     # three characters, one joined letter
    assert str(shapeStr(word, style.fontName, 10)) != word
    assert _rich("a < b \u2192 c") == "a &lt; b -&gt; c"

def test_pdf_text_is_justified_but_sql_is_not():
    from reports.export import _pdf_styles
    styles = _pdf_styles()
    assert styles["Normal"].alignment == 4 and styles["Code left"].alignment == 0

def test_outlier_check_matches_the_quality_card(con):
    t, q = outlier_check(con).set_index("trip_group"), quality_report(con)
    assert t.loc["All trips", "trips"] == q["clean"] and t.loc["All trips", "revenue_pct"] == 100
    assert t.loc["Fare outliers", "trips"] == q["iqr_outliers_fare_amount"]
    assert t.loc["Duration outliers", "trips"] == q["iqr_outliers_duration_min"]
