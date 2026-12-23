"""Data side: download, clean and query the taxi trips with DuckDB."""
import json, logging, os, time, urllib.request
import duckdb, pandas as pd

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("data_layer")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-10.parquet"
ZONE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
SHAPE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
PAYMENT = {1:"Credit card",2:"Cash",3:"No charge",4:"Dispute",5:"Unknown",6:"Voided trip"}
RATE = {1:"Standard",2:"JFK",3:"Newark",4:"Nassau/Westchester",5:"Negotiated",6:"Group ride"}

SAMPLE_ZONES = [(4,"Manhattan","Alphabet City"),(13,"Manhattan","Battery Park"),(43,"Manhattan","Central Park"),
(48,"Manhattan","Clinton East"),(68,"Manhattan","East Chelsea"),(79,"Manhattan","East Village"),
(87,"Manhattan","Financial District North"),(100,"Manhattan","Garment District"),(107,"Manhattan","Gramercy"),
(113,"Manhattan","Greenwich Village North"),(114,"Manhattan","Greenwich Village South"),(125,"Manhattan","Harlem"),
(132,"Queens","JFK Airport"),(138,"Queens","LaGuardia Airport"),(140,"Manhattan","Lenox Hill East"),
(141,"Manhattan","Lenox Hill West"),(142,"Manhattan","Lincoln Square East"),(143,"Manhattan","Lincoln Square West"),
(161,"Manhattan","Midtown Center"),(162,"Manhattan","Midtown East"),(163,"Manhattan","Midtown North"),
(164,"Manhattan","Midtown South"),(170,"Manhattan","Murray Hill"),(186,"Manhattan","Penn Station/Madison Sq West"),
(202,"Queens","Astoria"),(230,"Manhattan","Times Sq/Theatre District"),(234,"Manhattan","Union Sq"),
(236,"Manhattan","Upper East Side North"),(237,"Manhattan","Upper East Side South"),
(238,"Manhattan","Upper West Side North"),(239,"Manhattan","Upper West Side South"),
(246,"Manhattan","West Village"),(249,"Manhattan","West Village"),(255,"Brooklyn","Williamsburg"),
(256,"Brooklyn","Williamsburg"),(33,"Brooklyn","Brooklyn Heights"),(25,"Brooklyn","Boerum Hill")]

def _download(url, path):
    """Download to a temp file first, then move it in place."""
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    os.replace(tmp, path)

def make_sample(n=60000, seed=42):
    """Fake sample data, clearly labelled. Only for offline fallback."""
    import numpy as np
    rng = np.random.default_rng(seed)
    os.makedirs(DATA_DIR, exist_ok=True)
    zids = np.array([z[0] for z in SAMPLE_ZONES])
    pu = rng.choice(zids, n); do = rng.choice(zids, n)
    day = rng.integers(1, 32, n); hour = rng.choice(24, n, p=(lambda a: a/a.sum())(np.array([2,1,1,1,2,4,7,9,8,6,6,6,7,7,7,8,9,9,8,7,6,5,4,3],dtype=float)))
    minute = rng.integers(0, 60, n)
    dist = np.round(rng.gamma(2.0, 1.6, n) + 0.3, 2)
    dur = np.clip(dist * rng.normal(4.2, 1.0, n) + rng.normal(3, 2, n), 2, 120)
    pickup = pd.to_datetime(dict(year=2026, month=10, day=day, hour=hour, minute=minute))
    fare = np.round(3.0 + dist * 2.8 + rng.normal(0, 1.5, n), 2).clip(2.5)
    pay = rng.choice([1,2], n, p=[0.75,0.25])
    tip = np.where(pay==1, np.round(fare*rng.normal(0.18,0.07,n),2).clip(0), 0.0)
    df = pd.DataFrame({
        "VendorID": rng.choice([1,2], n), "tpep_pickup_datetime": pickup,
        "tpep_dropoff_datetime": pickup + pd.to_timedelta(dur, unit="m"),
        "passenger_count": rng.choice([1,2,3,4], n, p=[.7,.18,.08,.04]).astype(float),
        "trip_distance": dist, "RatecodeID": 1.0, "store_and_fwd_flag": "N",
        "PULocationID": pu, "DOLocationID": do, "payment_type": pay.astype(float),
        "fare_amount": fare, "extra": 0.5, "mta_tax": 0.5, "tip_amount": tip,
        "tolls_amount": 0.0, "improvement_surcharge": 1.0,
        "total_amount": np.round(fare+tip+2.0,2), "congestion_surcharge": 2.5,
        "Airport_fee": 0.0, "cbd_congestion_fee": 0.75})
    trip_path = os.path.join(DATA_DIR, "sample_trips.parquet")
    df.to_parquet(trip_path, index=False)
    zone_path = os.path.join(DATA_DIR, "sample_zones.csv")
    pd.DataFrame(SAMPLE_ZONES, columns=["LocationID","Borough","Zone"]).assign(service_zone="Yellow Zone").to_csv(zone_path, index=False)
    return trip_path, zone_path, True

def ensure_data(force_sample=False):
    """Give back (parquet, zone csv, is_sample). Downloads real data if needed."""
    os.makedirs(DATA_DIR, exist_ok=True)
    trip = os.path.join(DATA_DIR, "yellow_2026-10.parquet")
    zone = os.path.join(DATA_DIR, "zones.csv")
    if force_sample or os.environ.get("USE_SAMPLE_DATA") == "1":
        return make_sample()
    try:
        if not os.path.exists(trip) or os.path.getsize(trip) < 1_000_000:
            _download(TRIP_URL, trip)
        if not os.path.exists(zone):
            _download(ZONE_URL, zone)
        return trip, zone, False
    except Exception:
        return make_sample()

def shapefile_to_geojson(zip_path, out_path):
    """Zone shapefile -> small lat/lon GeoJSON, keyed by zone ID."""
    import shapefile
    from pyproj import Transformer
    to_ll = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)
    def ring(points):
        xs, ys = to_ll.transform([p[0] for p in points], [p[1] for p in points])
        out = []
        for x, y in zip(xs, ys):
            pt = [round(x, 4), round(y, 4)]          # ~10 m precision, plenty for a city map
            if not out or pt != out[-1]: out.append(pt)
        return out
    features = []
    with shapefile.Reader(zip_path) as shp:
        for sr in shp.iterShapeRecords():
            geo = sr.shape.__geo_interface__
            polys = [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
            coords = [[r for r in (ring(h) for h in poly) if len(r) >= 4] for poly in polys]
            coords = [p for p in coords if p]
            if coords:
                features.append({"type": "Feature", "id": int(sr.record.as_dict()["LocationID"]), "properties": {},
                                 "geometry": {"type": "MultiPolygon", "coordinates": coords}})
    with open(out_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)

def zone_geojson():
    """Zone GeoJSON, built once and cached. None if it cannot be built."""
    path = os.path.join(DATA_DIR, "zones.geojson")
    try:
        if not os.path.exists(path):
            zipped = os.path.join(DATA_DIR, "taxi_zones.zip")
            _download(SHAPE_URL, zipped); shapefile_to_geojson(zipped, path); os.remove(zipped)
        with open(path) as f: return json.load(f)
    except Exception as e:
        print(f"zone map unavailable: {e}"); return None

# Under 1 minute or 0.1 mile is a meter error, not a ride. Those rows gave
# "$10,000 per mile" trips that wrecked every per-mile average.
MIN_MINUTES, MAX_MINUTES, MIN_MILES = 1, 180, 0.1
CLEAN_STEPS = [
    ("Outside October", "tpep_pickup_datetime >= TIMESTAMP '2026-10-01' AND tpep_pickup_datetime < TIMESTAMP '2026-11-01'"),
    ("Bad duration", f"epoch(tpep_dropoff_datetime - tpep_pickup_datetime)/60.0 BETWEEN {MIN_MINUTES} AND {MAX_MINUTES}"),
    ("Negative money", "fare_amount >= 0 AND total_amount >= 0"),
    ("Under 0.1 mile", f"trip_distance >= {MIN_MILES}")]
CLEAN_WHERE = " AND ".join(rule for _, rule in CLEAN_STEPS)

def connect(trip_path=None, zone_path=None):
    """Open DuckDB with raw/zones/cleaned views, then lock external access."""
    if trip_path is None:
        trip_path, zone_path, _ = ensure_data()
    con = duckdb.connect()
    con.execute("SET threads=4"); con.execute("SET memory_limit='1200MB'")
    con.execute(f"CREATE VIEW raw_trips AS SELECT * FROM read_parquet('{trip_path}')")
    con.execute(f"CREATE VIEW zones AS SELECT LocationID AS zone_id, Borough AS borough, Zone AS zone FROM read_csv_auto('{zone_path}')")
    pay = " ".join([f"WHEN {k} THEN '{v}'" for k,v in PAYMENT.items()])
    rate = " ".join([f"WHEN {k} THEN '{v}'" for k,v in RATE.items()])
    con.execute(f"""CREATE VIEW trips AS
      SELECT tpep_pickup_datetime AS pickup_time, tpep_dropoff_datetime AS dropoff_time,
        CAST(pickup_time AS DATE) AS pickup_date, hour(pickup_time) AS pickup_hour,
        isodow(pickup_time)-1 AS weekday, isodow(pickup_time) >= 6 AS is_weekend,
        COALESCE(passenger_count,1) AS passenger_count, trip_distance,
        epoch(tpep_dropoff_datetime-tpep_pickup_datetime)/60.0 AS duration_min,
        PULocationID AS pu_zone_id, DOLocationID AS do_zone_id,
        pu.zone AS pickup_zone, pu.borough AS pickup_borough,
        do_.zone AS dropoff_zone, do_.borough AS dropoff_borough,
        payment_type, CASE payment_type {pay} ELSE 'Other' END AS payment_label,
        CASE RatecodeID {rate} ELSE 'Other' END AS rate_label,
        fare_amount, tip_amount, tolls_amount, total_amount,
        trip_distance / NULLIF(epoch(tpep_dropoff_datetime-tpep_pickup_datetime)/3600.0,0) AS speed_mph,
        total_amount / NULLIF(trip_distance,0) AS fare_per_mile
      FROM raw_trips r
      LEFT JOIN zones pu ON r.PULocationID = pu.zone_id
      LEFT JOIN zones do_ ON r.DOLocationID = do_.zone_id
      WHERE {CLEAN_WHERE}""")
    # Save cleaned trips + quality counts, then lock file/network access.
    q = _quality_counts(con)
    con.execute("CREATE TABLE trips_tbl AS SELECT * FROM trips")
    con.execute("DROP VIEW trips"); con.execute("ALTER TABLE trips_tbl RENAME TO trips")
    con.execute("CREATE TABLE zones_tbl AS SELECT * FROM zones")
    con.execute("DROP VIEW zones"); con.execute("ALTER TABLE zones_tbl RENAME TO zones")
    con.execute("CREATE TABLE raw_profile AS SELECT *, 0::BIGINT AS unique_values FROM (SUMMARIZE raw_trips)")
    for (c,) in con.execute("SELECT column_name FROM raw_profile").fetchall():      # SUMMARIZE only estimates this
        con.execute(f'UPDATE raw_profile SET unique_values = (SELECT count(DISTINCT "{c}") FROM raw_trips) WHERE column_name = ?', [c])
    con.execute("CREATE TABLE quality_kv (k VARCHAR, v BIGINT)")
    con.executemany("INSERT INTO quality_kv VALUES (?,?)", list(q.items()))
    # How many rows are left after each cleaning rule, one rule after another.
    left = con.execute("SELECT count(*), " + ", ".join(f"count(*) FILTER (WHERE {' AND '.join(r for _, r in CLEAN_STEPS[:i+1])})" for i in range(len(CLEAN_STEPS))) + " FROM raw_trips").fetchone()
    con.execute("CREATE TABLE cleaning_steps (i INTEGER, step VARCHAR, rows_left BIGINT)")
    con.executemany("INSERT INTO cleaning_steps VALUES (?,?,?)", [(i, s, n) for i, (s, n) in enumerate(zip(["Raw file"] + [s for s, _ in CLEAN_STEPS], left))])
    con.execute("DROP VIEW raw_trips")
    # Generated SQL should not reach files or network. Not a full sandbox, still worth it.
    # No try/except here on purpose: lock fails, app does not start.
    con.execute("SET enable_external_access=false"); con.execute("SET lock_configuration=true")
    return con

def _quality_counts(con):
    q = con.execute(f"""SELECT count(*) raw,
      count(*) FILTER (WHERE tpep_pickup_datetime < TIMESTAMP '2026-10-01' OR tpep_pickup_datetime >= TIMESTAMP '2026-11-01') outside_oct,
      count(*) FILTER (WHERE epoch(tpep_dropoff_datetime-tpep_pickup_datetime)/60.0 < {MIN_MINUTES}
                         OR epoch(tpep_dropoff_datetime-tpep_pickup_datetime)/60.0 > {MAX_MINUTES}) bad_duration,
      count(*) FILTER (WHERE fare_amount < 0 OR total_amount < 0) negative_money,
      count(*) FILTER (WHERE trip_distance < {MIN_MILES}) bad_distance,
      count(*) FILTER (WHERE passenger_count IS NULL) missing_passengers
      FROM raw_trips""").fetchdf().iloc[0].to_dict()
    q["clean"] = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    q["removed"] = int(q["raw"] - q["clean"])
    q["duplicate_rows"] = con.execute("SELECT count(*) - count(DISTINCT hash(r)) FROM raw_trips r").fetchone()[0]
    for col in ("fare_amount", "trip_distance", "duration_min"):
        # IQR outliers: counted and reported, not deleted.
        q[f"iqr_outliers_{col}"] = con.execute(f"""WITH b AS (SELECT quantile_cont({col},0.25) q1, quantile_cont({col},0.75) q3 FROM trips)
            SELECT count(*) FROM trips, b WHERE {col} < q1-1.5*(q3-q1) OR {col} > q3+1.5*(q3-q1)""").fetchone()[0]
    return {k: int(v) for k, v in q.items()}

def quality_report(con):
    """How many rows each cleaning rule removed (rules can overlap)."""
    try:
        return {k: int(v) for k, v in con.execute("SELECT k, v FROM quality_kv").fetchall()}
    except Exception:
        return _quality_counts(con)

def cleaning_steps(con):
    """Rows removed and left after each cleaning rule, in order."""
    d = con.execute('SELECT step, rows_left AS "left" FROM cleaning_steps ORDER BY i').fetchdf()
    d["removed"] = (-d["left"].diff()).fillna(0).astype(int)
    return d

def outlier_check(con):
    """Are the IQR outliers errors or real long trips? One row per rule, plus all trips."""
    airport = "(pickup_zone ILIKE '%airport%' OR dropoff_zone ILIKE '%airport%')"
    facts = f"""count(*) AS trips, round(100*avg(CASE WHEN {airport} THEN 1 ELSE 0 END), 1) AS airport_pct,
        round(100*avg(CASE WHEN speed_mph BETWEEN 1 AND 70 THEN 1 ELSE 0 END), 1) AS possible_speed_pct,
        round(median(trip_distance), 2) AS median_miles, round(median(duration_min), 1) AS median_minutes,
        round(100*sum(total_amount)/(SELECT sum(total_amount) FROM trips), 1) AS revenue_pct"""
    parts = [f"SELECT 'All trips' AS trip_group, {facts} FROM trips"]
    for col, name in (("fare_amount", "Fare outliers"), ("trip_distance", "Distance outliers"), ("duration_min", "Duration outliers")):
        q1, q3 = con.execute(f"SELECT quantile_cont({col},0.25), quantile_cont({col},0.75) FROM trips").fetchone()
        low, high = float(q1 - 1.5*(q3 - q1)), float(q3 + 1.5*(q3 - q1))
        parts.append(f"SELECT '{name}', {facts} FROM trips WHERE {col} < {low} OR {col} > {high}")
    return con.execute(" UNION ALL ".join(parts)).fetchdf()

def column_profile(con):
    """Missing % and basic stats per raw column, taken before cleaning."""
    return con.execute("""SELECT column_name, column_type, null_percentage AS missing_pct,
        unique_values, min, max, avg, std FROM raw_profile""").fetchdf()

DESCRIPTIONS = {
 "pickup_time":"Trip start timestamp","dropoff_time":"Trip end timestamp","pickup_date":"Calendar day of the pickup","duration_min":"Trip duration in minutes","trip_distance":"Meter distance in miles (known only after trip)",
 "total_amount":"Total charged to passenger in USD (revenue)","fare_amount":"Meter fare in USD","tip_amount":"Card tip only; cash tips are not recorded",
 "pickup_zone":"Pickup taxi zone name","pickup_borough":"Pickup borough","dropoff_zone":"Drop-off taxi zone name","dropoff_borough":"Drop-off borough",
 "pu_zone_id":"Pickup zone number; show pickup_zone instead","do_zone_id":"Drop-off zone number; show dropoff_zone instead",
 "payment_type":"Payment code; use payment_label instead","is_weekend":"true on Saturday and Sunday","tolls_amount":"Bridge and tunnel tolls in USD",
 "rate_label":"Fare type, NOT a place. JFK means the flat fare between JFK and Manhattan in either direction, so it never tells where a trip started",
 "payment_label":"Payment method in words","pickup_hour":"Hour of day 0-23","weekday":"0=Monday ... 6=Sunday",
 "passenger_count":"Number of passengers","speed_mph":"Average speed of ONE trip in miles per hour; low means slow traffic","fare_per_mile":"Total amount per mile of ONE trip; for a group use sum(total_amount)/sum(trip_distance)"}
SYNONYMS = {"revenue/income/money made":"total_amount","ride time/how long":"duration_min",
 "area/neighborhood":"pickup_zone",
 "cost per mile/expensive per mile":"sum(total_amount)/sum(trip_distance)","rush hour":"weekday<5 AND pickup_hour IN (7,8,16,17,18)",
 "generous passengers":"tip_amount/fare_amount with payment_label='Credit card'"}

def schema_dict(con):
    """Column info for the LLM prompt and the report."""
    cols = con.execute("DESCRIBE SELECT * FROM trips").fetchdf()
    out = []
    for _, r in cols.iterrows():
        c = r["column_name"]
        stats = con.execute(f'SELECT count(*) FILTER (WHERE "{c}" IS NULL), count(DISTINCT "{c}") FROM trips').fetchone()
        samples = [str(x[0]) for x in con.execute(f'SELECT DISTINCT "{c}" FROM trips WHERE "{c}" IS NOT NULL LIMIT 3').fetchall()]
        out.append({"column": c, "type": r["column_type"], "nulls": int(stats[0]),
                    "unique": int(stats[1]), "samples": samples,
                    "description": DESCRIPTIONS.get(c, "")})
    return {"table": "trips", "columns": out, "synonyms": SYNONYMS,
            "rules": ["tip_amount covers card tips only: filter payment_label='Credit card' for tip analysis",
                      "cost or fare per mile of a group is sum(total_amount)/sum(trip_distance), never avg(fare_per_mile)",
                      "October 2026 has five Thursdays, Fridays and Saturdays but four of each other weekday: compare weekdays with trips per day, count(*)/count(DISTINCT pickup_date)",
                      "October 2026 yellow taxi trips, already cleaned",
                      "a trip 'from' or 'leaving' a place means the pickup columns, 'to' or 'going to' a place means the drop-off columns",
                      "airports are zones: 'JFK Airport', 'LaGuardia Airport' and 'Newark Airport' in pickup_zone or dropoff_zone",
                      "night means pickup_hour >= 22 OR pickup_hour <= 5 unless the user gives hours",
                      "zone IDs joined to zone names; there are no GPS coordinates"]}

ALLOWED_GROUP = {"pickup_borough","dropoff_borough","pickup_zone","dropoff_zone","payment_label","rate_label",
                 "pickup_hour","weekday","pickup_date","is_weekend","passenger_count"}
ALLOWED_METRIC = {"total_amount","fare_amount","tip_amount","duration_min","trip_distance","speed_mph","fare_per_mile"}

def aggregate(con, group_by, metrics=("total_amount",)):
    """Group-by aggregates for one allowed column. Returns (df, seconds)."""
    return filtered_aggregate(con, {}, group_by, metrics)

def filtered_aggregate(con, filters, group_by, metrics=("total_amount",)):
    """aggregate() with filters. Parameters only, no string-built values."""
    if group_by not in ALLOWED_GROUP: raise ValueError(f"group_by not allowed: {group_by}")
    bad = [m for m in metrics if m not in ALLOWED_METRIC]
    if bad: raise ValueError(f"metrics not allowed: {bad}")
    where, params = [], []
    for col, val in (filters or {}).items():
        if col in ("pickup_borough","payment_label","dropoff_borough") and val:
            where.append(f"{col} IN ({','.join('?'*len(val))})"); params += list(val)
        elif col == "hour_range":
            where.append("pickup_hour BETWEEN ? AND ?"); params += list(val)
        elif col == "date_range":
            where.append("pickup_date BETWEEN ? AND ?"); params += [str(val[0]), str(val[1])]
        elif col == "max_distance":
            where.append("trip_distance <= ?"); params.append(float(val))
    sel = ", ".join([f"count(*) AS trips"] + [f"sum({m}) AS sum_{m}, avg({m}) AS avg_{m}, min({m}) AS min_{m}, max({m}) AS max_{m}" for m in metrics])
    sql = f"SELECT {group_by}, {sel} FROM trips"
    if where: sql += " WHERE " + " AND ".join(where)
    sql += f" GROUP BY {group_by} ORDER BY trips DESC LIMIT 1000"
    t0 = time.perf_counter(); df = con.execute(sql, params).fetchdf()
    secs = round(time.perf_counter() - t0, 4)
    log.info("query group_by=%s filters=%s rows=%d seconds=%.4f", group_by, filters, len(df), secs)
    return df, secs
