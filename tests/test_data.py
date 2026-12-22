from data_layer.core import make_sample, connect, aggregate, filtered_aggregate
def test_sample_pipeline():
    trip, zone, is_sample = make_sample(2000)
    assert is_sample
    con = connect(trip, zone)
    assert con.execute("SELECT count(*) FROM trips").fetchone()[0] > 1500
    df, secs = aggregate(con, "pickup_borough")
    assert len(df) >= 2 and "trips" in df.columns
    df2, _ = filtered_aggregate(con, {"hour_range": (7,9)}, "payment_label")
    assert len(df2) >= 1
