"""v4 stuff: Bangla/English AI + reports, fare, peak, ZIP, assets."""
import io, json, os, zipfile
import pandas as pd
from llm.pipeline import detect_language, fallback_sql
from features import fare_estimate, peak_cell, charts_zip
from reports.export import make_pdf, make_docx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAILY = pd.DataFrame({"pickup_date": pd.to_datetime(["2026-10-01", "2026-10-02"]),
                      "trips": [100, 120], "avg_fare": [15.0, 16.0]})

def test_detect_language():
    assert detect_language("কোন বরোতে সবচেয়ে বেশি ট্রিপ?") == "bn"
    assert detect_language("Which borough has most trips?") == "en"

def test_bangla_fallback_sql():
    sql, err = fallback_sql("বরো অনুযায়ী মোট আয় কত?")
    assert err is None and "pickup_borough" in sql and "revenue" in sql
    sql, err = fallback_sql("ট্রিপের সময় আবহাওয়া কেমন ছিল?")
    assert sql is None and err

def test_benchmark_has_bangla():
    qs = json.load(open(os.path.join(ROOT, "benchmark", "questions.json"), encoding="utf-8"))
    assert len(qs) == 15
    assert sum(1 for q in qs if detect_language(q["question"]) == "bn") == 5

def test_fare_estimate_rush_uplift():
    plain = fare_estimate(5, 3.0, hour=12)
    rush = fare_estimate(5, 3.0, hour=17)
    assert rush["estimate"] > plain["estimate"]
    assert plain["low"] < plain["estimate"] < plain["high"]

def test_peak_and_zip():
    heat = pd.DataFrame({"weekday": [0, 4], "pickup_hour": [8, 17], "trips": [10, 99]})
    assert peak_cell(heat) == {"weekday": 4, "hour": 17, "trips": 99}
    data = charts_zip({"a": b"PNGDATA", "b.png": b"PNG2"})
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["a.png", "b.png"]

def test_bangla_reports():
    ai = {"question": "মোট আয় কত?", "provider": "Groq", "answer": "**মোট আয় বেশি।**",
          "caption": "", "sql": "SELECT 1", "df": pd.DataFrame({"x": [1]}), "chart": None}
    pdf = make_pdf("meta", {"ট্রিপ": 10}, {"Raw rows": 12}, DAILY, "বিবরণ লেখা।", ai, lang="bn")
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
    docx = make_docx("meta", {"ট্রিপ": 10}, {"Raw rows": 12}, DAILY, "বিবরণ লেখা।", ai, lang="bn")
    assert docx[:2] == b"PK" and len(docx) > 2000

def test_assets_exist():
    for rel in ("assets/logo.svg", "assets/icon.png", "assets/fonts/NotoSansBengali-Regular.ttf",
                ".streamlit/config.toml"):
        assert os.path.getsize(os.path.join(ROOT, rel)) > 100, rel

def test_ab_compare():
    from features import ab_compare
    r = ab_compare([10, 12, 11, 13], [5, 6, 5, 6])
    assert r["mean_a"] > r["mean_b"] and r["diff_pct"] > 50 and r["welch_t"] > 2

def test_line_icons_and_site_icon():
    from icons import icon, _PATHS
    for name in ("overview","explore","ai","predict","anomalies","fare","heatmap","zone",
                 "compare","story","export","filter","theme","language","taxi"):
        svg = icon(name)
        assert svg.startswith("<svg") and 'stroke="currentColor"' in svg and name in _PATHS
    from PIL import Image
    assert Image.open(os.path.join(ROOT, "assets/icon.png")).size == (512, 512)
    src = open(os.path.join(ROOT, "app.py")).read()
    assert 'page_icon=os.path.join(ROOT0, "assets", "icon.png")' in src
    assert "☀️" not in src and "🌙" not in src
