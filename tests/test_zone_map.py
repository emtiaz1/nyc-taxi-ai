"""Shapefile conversion, tested on one tiny made-up zone."""
import json, zipfile
import pandas as pd, shapefile
from pyproj import Transformer
from data_layer.core import shapefile_to_geojson
from viz.charts import zone_map
def test_conversion_lands_in_new_york(tmp_path):
    ft = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)
    ring = [ft.transform(x, y) for x, y in [(-74.0, 40.7), (-74.0, 40.72), (-73.98, 40.72), (-73.98, 40.7), (-74.0, 40.7)]]
    with shapefile.Writer(str(tmp_path / "z")) as w:
        w.field("LocationID", "N"); w.poly([ring]); w.record(4)
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        for e in ("shp", "shx", "dbf"): z.write(tmp_path / f"z.{e}", f"taxi_zones/z.{e}")
    shapefile_to_geojson(str(tmp_path / "z.zip"), str(tmp_path / "z.json"))
    g = json.load(open(tmp_path / "z.json")); x, y = g["features"][0]["geometry"]["coordinates"][0][0][0]
    assert g["features"][0]["id"] == 4 and abs(x + 74) < 0.03 and abs(y - 40.7) < 0.03
    assert zone_map(pd.DataFrame({"zone_id": [4], "pickup_zone": ["A"], "trips": [3]}), g).data

def test_map_background_follows_the_theme():
    from viz.charts import set_theme
    df, shapes = pd.DataFrame({"zone_id": [4], "pickup_zone": ["A"], "trips": [3]}), {"type": "FeatureCollection", "features": []}
    seen = []
    for theme in ("light", "dark"):
        set_theme(theme); seen.append(zone_map(df, shapes).layout.map.layers[0].color)
    assert seen == ["#FFFFFF", "#0B1220"]
