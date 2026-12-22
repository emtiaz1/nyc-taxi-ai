"""Download real Oct-2026 TLC data, profile it, write schema.json + quality.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_layer.core import ensure_data, connect, quality_report, schema_dict, zone_geojson
if __name__ == "__main__":
    trip, zone, is_sample = ensure_data()
    con = connect(trip, zone)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump(schema_dict(con), open(os.path.join(root, "schema.json"), "w"), indent=1, default=str)
    q = quality_report(con); q["is_sample"] = is_sample
    json.dump(q, open(os.path.join(root, "quality.json"), "w"), indent=1)
    print("zone map:", "ready" if zone_geojson() else "NOT available")
    print("sample" if is_sample else "real TLC data", q)
