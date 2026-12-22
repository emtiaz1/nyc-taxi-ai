"""What-if, zone picks, report QR. Small numbers, easy to check by hand."""
import io, os, zipfile
import pandas as pd
from features import whatif_simulator, zone_recommendations
from reports.export import qr_png, make_pdf, make_docx, APP_URL

DAILY = pd.DataFrame({"pickup_date": pd.to_datetime(["2026-10-01", "2026-10-02"]),
                      "trips": [100, 120], "avg_fare": [15.0, 16.0]})

def test_whatif_fare_up():
    r = whatif_simulator(1000, 20000, 10, -0.3)
    assert r["trips_new"] == 970 and r["trips_change_pct"] == -3.0
    assert r["revenue_new"] == 21340.0 and r["revenue_change_pct"] == 6.7

def test_whatif_fare_down_and_no_change():
    assert whatif_simulator(1000, 20000, -10, -0.3)["trips_new"] == 1030
    same = whatif_simulator(500, 9000, 0, -0.5)
    assert same["trips_new"] == 500 and same["revenue_new"] == 9000

def test_zone_recommendations_rank_and_reason():
    zones = pd.DataFrame([
        {"pickup_zone": "Busy Rich", "pickup_borough": "Manhattan", "trips": 5000,
         "revenue": 150000, "active_hours": 100},
        {"pickup_zone": "Quiet Cheap", "pickup_borough": "Bronx", "trips": 200,
         "revenue": 2000, "active_hours": 100},
        {"pickup_zone": "Tiny", "pickup_borough": "Queens", "trips": 10,
         "revenue": 9999, "active_hours": 2}])
    recs = zone_recommendations(zones, top_n=2)
    assert list(recs["pickup_zone"]) == ["Busy Rich", "Quiet Cheap"]  # Tiny dropped
    assert recs.iloc[0]["revenue_per_hour"] == 1500
    assert recs.iloc[0]["reason"]
    bn = zone_recommendations(zones, top_n=1, lang="bn")
    assert bn.iloc[0]["reason"] != recs.iloc[0]["reason"]

def test_qr_png_and_reports_carry_it():
    png = qr_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 200
    assert APP_URL == "https://nyc-taxi-ai.streamlit.app/"
    pdf = make_pdf("meta", {"Trips": 10}, {"Raw rows": 12}, DAILY, "Story.")
    assert pdf[:4] == b"%PDF"
    from pypdf import PdfReader
    text = "".join(pg.extract_text() or "" for pg in PdfReader(io.BytesIO(pdf)).pages)
    assert APP_URL in text and "Scan to open" in text
    docx = make_docx("meta", {"Trips": 10}, {"Raw rows": 12}, DAILY, "Story.")
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        assert any(n.startswith("word/media/") for n in z.namelist())
        assert APP_URL in z.read("word/document.xml").decode("utf-8")

def test_new_icons_exist():
    from icons import icon, _PATHS
    for name in ("whatif", "recommend", "qr"):
        assert name in _PATHS and icon(name).startswith("<svg")
