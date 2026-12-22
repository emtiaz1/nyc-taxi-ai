import pandas as pd
from viz.charts import choose_chart, auto_chart, chart_columns, sankey
def test_rules():
    assert choose_chart(pd.DataFrame({"pickup_date":["2026-10-01","2026-10-02"],"trips":[5,6]})) == "line"
    assert choose_chart(pd.DataFrame({"borough":["Queens","Bronx"],"trips":[5,6]})) == "bar"
    assert choose_chart(pd.DataFrame({"a":[1.0,2.0],"b":[2.0,3.0]})) == "scatter"
    assert choose_chart(pd.DataFrame()) == "table"

def test_hour_is_a_time_axis():
    df = pd.DataFrame({"pickup_hour": [1, 2], "trips": [5, 6], "avg_total": [1.0, 2.0]})
    fig = auto_chart(df)
    assert choose_chart(df) == "line" and fig.layout.xaxis.title.text == "Pickup hour" and chart_columns(df, "line") == ("pickup_hour", "trips")
def test_yes_no_column_is_a_category():
    assert choose_chart(pd.DataFrame({"is_weekend": [True, False], "trips": [5, 6]})) == "bar"
def test_override():
    df = pd.DataFrame({"borough": ["Queens", "Bronx"], "trips": [5, 6], "fare": [1.0, 2.0]})
    assert auto_chart(df, "scatter").data[0].type.startswith("scatter") and auto_chart(df, "table") is None
def test_sankey_keeps_pickup_and_dropoff_apart():
    df = pd.DataFrame({"pickup_borough": ["Queens", "Bronx"], "dropoff_borough": ["Queens", "Queens"], "trips": [5, 6]})
    link = sankey(df).data[0].link
    assert not set(link.source) & set(link.target)
