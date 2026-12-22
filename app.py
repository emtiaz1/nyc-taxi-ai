"""NYC Taxi AI Analytics Platform — CSE638 Deep Learning capstone (Streamlit entry point).

Team: Montakir Emtiaz Ahmed (262-25-017), Pulak Debnath (262-25-009)
Teacher: Sadat Hasan, Dept. of CSE, Daffodil International University.
Run: streamlit run app.py
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import plotly.express as px
import streamlit as st

from data_layer.core import ensure_data, connect, quality_report, schema_dict, filtered_aggregate, column_profile, zone_geojson
from llm.pipeline import ask, preset_insights, narrate, has_key, LLMError, Memory, PRESET_TASKS
from viz.charts import (dual_axis_line, zone_map, zone_chart, anomaly_scatter, heatmap, box_plot, sankey,
                        stacked_bar, choose_chart, chart_columns, auto_chart, label)
from reports.export import make_pdf, make_docx, result_chart

st.set_page_config(page_title="NYC Taxi AI Analytics", layout="wide")
META = ("Course: Deep Learning (CSE638) | Teacher: Sadat Hasan, Adj. Faculty, CSE, "
        "Daffodil International University | Montakir Emtiaz Ahmed 262-25-017, Pulak Debnath 262-25-009")

# Copy secrets to the environment once, so the background LLM thread can read them.
try:
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
        if st.secrets.get(name): os.environ.setdefault(name, st.secrets[name])
except Exception:
    pass   # no secrets file on a local run

ROOT = os.path.dirname(os.path.abspath(__file__))
SVG = {"toImageButtonOptions": {"format": "svg"}}   # camera icon on every chart saves SVG

def show(fig):
    """Draw a chart with the shared settings."""
    st.plotly_chart(fig, width="stretch", config=SVG)

def with_clock(label, fn, *args):
    """Run a slow call in a thread and show elapsed seconds while waiting."""
    t0, box = time.time(), st.empty()
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(fn, *args)
        while not job.done():
            box.info(f"{label} {time.time() - t0:.1f} s"); time.sleep(0.2)
    box.empty()
    return job.result()

def explain_button(key, task, data_text):
    """Button that asks the LLM to explain a table and keeps the text on screen after reruns."""
    if st.button("Explain with AI", key=f"b_{key}", disabled=not has_key(), help=None if has_key() else "Add an LLM key first"):
        try: st.session_state[f"t_{key}"] = (data_text, *with_clock("Writing explanation...", narrate, task, data_text))
        except LLMError as e: st.error(f"LLM failed: {e}")
    saved = st.session_state.get(f"t_{key}")
    if saved and saved[0] == data_text:      # hide text written for older data or filters
        st.markdown(saved[1]); st.caption(f"Written by {saved[2]} from the table above.")

@st.cache_resource(show_spinner="Loading October 2026 taxi data (first run downloads ~75 MB)...")
def load():
    trip, zone, is_sample = ensure_data()
    con = connect(trip, zone)
    return con, is_sample, quality_report(con), schema_dict(con), column_profile(con), None if is_sample else zone_geojson()

base, is_sample, quality, schema, profile, shapes = load()
con = base.cursor()   # each session run uses its own cursor on the shared table

@st.cache_data
def q(sql):
    return base.cursor().execute(sql).fetchdf()

st.title("NYC Taxi AI Analytics Platform")
st.caption(META)
if is_sample:
    st.warning("SAMPLE DATA: real TLC download failed, showing a labelled synthetic sample. "
               "Run scripts/build_data.py with internet to load real October 2026 data.")
else:
    st.success(f"Real TLC data: {quality['clean']:,} cleaned October 2026 yellow taxi trips "
               f"(from {quality['raw']:,} raw rows).")

# ---- shared filters -------------------------------------------------------
st.sidebar.header("Filters")
boroughs = st.sidebar.multiselect("Pickup borough",
    ["Manhattan","Queens","Brooklyn","Bronx","Staten Island","EWR"], default=[])
payments = st.sidebar.multiselect("Payment type", ["Credit card","Cash"], default=[])
OCT = (pd.Timestamp("2026-10-01").date(), pd.Timestamp("2026-10-31").date())
dates = st.sidebar.slider("Pickup date", *OCT, OCT, format="DD MMM")
hour_range = st.sidebar.slider("Pickup hour", 0, 23, (0, 23))
max_dist = st.sidebar.slider("Max distance (miles)", 1, 50, 50)
filters = {"pickup_borough": boroughs, "payment_label": payments,
           "date_range": dates, "hour_range": hour_range, "max_distance": max_dist}
where_bits, params = ["pickup_date BETWEEN ? AND ?", "pickup_hour BETWEEN ? AND ?", "trip_distance <= ?"], [str(dates[0]), str(dates[1]), hour_range[0], hour_range[1], max_dist]
if boroughs:
    where_bits.append(f"pickup_borough IN ({','.join('?'*len(boroughs))})"); params += boroughs
if payments:
    where_bits.append(f"payment_label IN ({','.join('?'*len(payments))})"); params += payments
WHERE = " AND ".join(where_bits)
def fq(sql):
    return con.execute(sql, params).fetchdf()

kpis = fq(f"""SELECT count(*) trips, sum(total_amount) revenue, avg(duration_min) avg_duration_min,
    avg(fare_amount) avg_fare, avg(trip_distance) avg_distance FROM trips WHERE {WHERE}""").iloc[0].to_dict()
if not kpis["trips"]:
    st.warning("No trips match these filters. Widen them in the sidebar."); st.stop()
daily = fq(f"""SELECT pickup_date, count(*) trips, avg(fare_amount) avg_fare
    FROM trips WHERE {WHERE} GROUP BY 1 ORDER BY 1""")

tab_over, tab_explore, tab_ai, tab_pred, tab_anom = st.tabs(
    ["Overview", "Explore", "AI Assistant", "Predict", "Anomalies"])

with tab_over:
    c = st.columns(5)
    c[0].metric("Trips", f"{int(kpis['trips']):,}")
    c[1].metric("Revenue (USD)", f"{kpis['revenue']/1e6:,.1f}M" if kpis["revenue"] >= 1e6 else f"{kpis['revenue']:,.0f}")
    c[2].metric("Avg duration (min)", f"{kpis['avg_duration_min']:.1f}")
    c[3].metric("Avg fare (USD)", f"{kpis['avg_fare']:.2f}")
    c[4].metric("Avg distance (mi)", f"{kpis['avg_distance']:.2f}")
    st.subheader("Data quality card")
    quality_names = {"raw": "Raw rows", "outside_oct": "Outside October", "bad_duration": "Duration not between 0 and 180 min",
        "negative_money": "Negative fare or total", "bad_distance": "Zero or negative distance", "missing_passengers": "Missing passenger count (filled with 1)",
        "clean": "Rows after cleaning", "removed": "Rows removed", "duplicate_rows": "Exact duplicate rows",
        "iqr_outliers_fare_amount": "Fare outliers (IQR)", "iqr_outliers_trip_distance": "Distance outliers (IQR)",
        "iqr_outliers_duration_min": "Duration outliers (IQR)"}
    st.dataframe(pd.DataFrame([{"Check": quality_names.get(k, k), "Rows": f"{v:,}", "% of raw": f"{100*v/quality['raw']:.2f}"} for k, v in quality.items()]), height=460,
                 width="stretch", hide_index=True)
    st.caption("Cleaning: October 2026 only, duration 0-180 min, fare/total >= 0, distance > 0. "
               "Reasons can overlap. tip_amount covers card tips only. Duplicates and IQR outliers are reported, not removed.")
    with st.expander("Missing values and statistics for every raw column"):
        st.dataframe(profile, width="stretch", hide_index=True)
    show(dual_axis_line(daily))
    all_zones = fq(f"""SELECT pu_zone_id AS zone_id, any_value(pickup_zone) AS pickup_zone, count(*) trips, avg(total_amount) avg_total,
        median(duration_min) median_duration FROM trips WHERE {WHERE} GROUP BY 1 ORDER BY trips DESC""")
    metric = st.selectbox("Map metric", ["trips", "avg_total", "median_duration"], format_func=label)
    if shapes: show(zone_map(all_zones, shapes, metric))
    else: st.info("Zone map needs the TLC zone shapes; they are not used with sample data or without internet.")
    show(zone_chart(all_zones.head(20), metric))

with tab_explore:
    heat = fq(f"SELECT weekday, pickup_hour, count(*) trips FROM trips WHERE {WHERE} GROUP BY 1,2")
    show(heatmap(heat))
    sample = fq(f"""SELECT pickup_borough, payment_label, fare_amount FROM trips
        WHERE {WHERE} ORDER BY hash(pickup_time) LIMIT 20000""")
    by = st.selectbox("Box plot by", ["pickup_borough", "payment_label"], format_func=label)
    show(box_plot(sample, by))
    flows = fq(f"""SELECT pickup_borough, dropoff_borough, count(*) trips FROM trips
        WHERE {WHERE} GROUP BY 1,2 HAVING count(*) > 100""")
    show(sankey(flows))
    names = fq(f"SELECT DISTINCT pickup_borough FROM trips WHERE {WHERE} AND pickup_borough IS NOT NULL ORDER BY 1")["pickup_borough"].tolist()
    level = st.selectbox("Drill down", ["All boroughs"] + names, help="Pick a borough to see its 15 busiest zones")
    if level == "All boroughs":
        stacked = fq(f"SELECT pickup_borough, payment_label, count(*) trips FROM trips WHERE {WHERE} GROUP BY 1,2")
        show(stacked_bar(stacked))
    else:
        stacked = con.execute(f"""WITH z AS (SELECT * FROM trips WHERE {WHERE} AND pickup_borough = ?),
            top AS (SELECT pickup_zone FROM z GROUP BY 1 ORDER BY count(*) DESC LIMIT 15)
            SELECT pickup_zone, payment_label, count(*) trips FROM z WHERE pickup_zone IN (SELECT pickup_zone FROM top)
            GROUP BY 1,2""", params + [level]).fetchdf()
        show(stacked_bar(stacked, x="pickup_zone", place=f"busiest zones in {level}"))
    agg, secs = filtered_aggregate(con, filters, "pickup_borough")
    st.subheader(f"Filtered aggregate by borough ({secs}s)")
    st.dataframe(agg, width="stretch")

with tab_ai:
    st.write("Ask in plain language. Generated SQL is parsed and checked by the SQL guard before it runs. "
             "Without a Gemini/Groq key, a labelled rule-based demo answers a few fixed questions only.")
    if "memory" not in st.session_state: st.session_state.memory = Memory()
    if st.button("Reset conversation memory"):
        st.session_state.memory.reset(); st.session_state.pop("answer", None); st.success("Memory cleared.")
    memory_box = st.empty()
    question = st.text_input("Question", "Which borough has the longest trips?")
    use_filters = st.checkbox("Apply the sidebar filters to my question", value=False)
    if st.button("Ask", type="primary"):
        text = json.dumps({k: v for k, v in filters.items() if v}, default=str) if use_filters else ""
        # Saved in the session, so changing the chart type or a filter does not lose the answer.
        st.session_state.answer = with_clock("Generating SQL, checking it, running it...", ask, base, schema,
                                             question, st.session_state.memory, text)
    turns = st.session_state.memory.turns
    memory_box.caption(f"Memory: {len(turns)} of 5 turns. " + (" > ".join(t["question"] for t in turns) if turns else "Ask a follow-up after your first question."))
    r = st.session_state.get("answer")
    ai = None
    if r:
        st.markdown(f"**Question:** {r['question']}")
        st.caption(f"Answered by: {r['provider']} | {r['seconds']}s | retries: {r['retries']}")
        if r["sql"]: st.code(r["sql"], language="sql")
        (st.error if r["error"] else st.markdown)(r["answer"])
        if r["note"]: st.warning(r["note"])
        ai = {**r, "chart": None}
        if r["df"] is not None:
            kind = st.selectbox("Chart type (auto-chosen, override allowed)", ["auto", "line", "bar", "scatter", "table"])
            chosen = choose_chart(r["df"]) if kind == "auto" else kind
            fig = auto_chart(r["df"], chosen)
            if fig is not None:
                show(fig)
                st.caption(r["caption"] or f"Chart type: {chosen}. The AI caption needs an LLM key.")
                x, y = chart_columns(r["df"], chosen)
                ai["chart"] = result_chart(r["df"], x, y, chosen)
                c1, c2 = st.columns(2)
                c1.download_button("Download chart PNG", ai["chart"], "chart.png", "image/png")
                c2.download_button("Download chart SVG", result_chart(r["df"], x, y, chosen, "svg"), "chart.svg", "image/svg+xml")
            elif chosen != "table": st.info(f"This result does not fit a {chosen} chart.")
            st.dataframe(r["df"], width="stretch")
            st.download_button("Download result CSV", r["df"].to_csv(index=False), "result.csv", "text/csv")
    st.subheader("Preset insights")
    for name, df in preset_insights(base, WHERE, params).items():
        with st.expander(name):
            st.dataframe(df, width="stretch")
            explain_button(name, PRESET_TASKS[name], df.round(2).to_csv(index=False))
    st.subheader("Export report")
    st.caption("Includes the filters, key numbers and the AI answer shown above.")
    narrative = (f"In October 2026 there were {int(kpis['trips']):,} cleaned trips in the current filter, "
                 f"revenue USD {kpis['revenue']:,.0f}, average duration {kpis['avg_duration_min']:.1f} minutes "
                 f"and average fare USD {kpis['avg_fare']:.2f}.")
    filter_text = (f"borough: {', '.join(boroughs) or 'all'}; payment: {', '.join(payments) or 'all'}; dates: {dates[0]:%d %b} to "
                   f"{dates[1]:%d %b %Y}; hours: {hour_range[0]} to {hour_range[1]}; distance up to {max_dist} miles")
    report_kpis = {"Trips": int(kpis["trips"]), "Revenue (USD)": kpis["revenue"], "Average duration (min)": kpis["avg_duration_min"],
                   "Average fare (USD)": kpis["avg_fare"], "Average distance (miles)": kpis["avg_distance"]}
    report_quality = {quality_names.get(k, k): v for k, v in quality.items()}
    meta = META + f" | Filters: {filter_text} | {'SAMPLE DATA' if is_sample else 'Real TLC October 2026 data'}"
    c1, c2 = st.columns(2)
    if c1.button("Prepare reports"):      # built on request, so ordinary clicks stay fast
        with st.spinner("Building PDF and Word files..."):
            st.session_state.files = (meta, r["question"] if r else None,
                make_pdf(meta, report_kpis, report_quality, daily, narrative, ai), make_docx(meta, report_kpis, report_quality, daily, narrative, ai))
    files = st.session_state.get("files")
    if files and files[:2] == (meta, r["question"] if r else None):
        c1.download_button("Download PDF report", files[2], "nyc_taxi_report.pdf", "application/pdf")
        c2.download_button("Download Word report", files[3], "nyc_taxi_report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document")

with tab_pred:
    st.write("Trip-time prediction from pickup-known inputs only. Meter distance, fare and drop-off time "
             "are excluded because they leak the answer. Time split: train Oct 1-20, test Oct 26-31.")
    if os.path.exists(os.path.join(ROOT, "results.json")):
        res = json.load(open(os.path.join(ROOT, "results.json")))
        st.subheader("Model comparison (real run, saved in results.json)")
        st.dataframe(pd.DataFrame(res["prediction"]["metrics"]).T, width="stretch")
        imp = pd.DataFrame(res["prediction"]["importance"].items(), columns=["feature", "importance"])
        show(px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h", title="Permutation importance (scikit-learn MLP)"))
        explain_button("importance", "Explain in plain language what drives predicted trip time and how the models compare. "
                       "MAE is average error in minutes. Importance is not cause.",
                       json.dumps({"importance": res["prediction"]["importance"], "metrics": res["prediction"]["metrics"]}))
    if os.path.exists(os.path.join(ROOT, "ml", "torch_results.json")):
        tr = json.load(open(os.path.join(ROOT, "ml", "torch_results.json")))
        st.subheader("PyTorch network with zone embeddings" + (" (SAMPLE DATA)" if tr["is_sample"] else ""))
        st.write(tr["metrics"])
        show(px.line(pd.DataFrame(tr["history"]), x="epoch", y=["train_loss", "val_loss"], title="Training and validation loss"))
    @st.cache_resource(show_spinner="Training models (first time only)...")
    def bundle():
        from ml.models import pair_median_distances, train_all
        pair = pair_median_distances(base)
        metrics, b = train_all(base, pair)
        return metrics, b
    zone_list = q("SELECT zone_id, zone, borough FROM zones ORDER BY zone")
    labels = {f"{r.zone} ({r.borough})": int(r.zone_id) for r in zone_list.itertuples()}
    c1, c2 = st.columns(2)
    pu = c1.selectbox("Pickup zone", list(labels), index=list(labels).index("Midtown Center (Manhattan)") if "Midtown Center (Manhattan)" in labels else 0)
    do = c2.selectbox("Drop-off zone", list(labels), index=list(labels).index("JFK Airport (Queens)") if "JFK Airport (Queens)" in labels else 1)
    hour = st.slider("Pickup hour", 0, 23, 17)
    weekday = st.selectbox("Weekday", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
    passengers = st.slider("Passengers", 1, 6, 1)
    if st.button("Predict trip time", type="primary"):
        from ml.models import predict
        metrics, b = bundle()
        mins = predict(b, labels[pu], labels[do], hour, ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].index(weekday), passengers)
        st.session_state.pred = (f"{pu} to {do}, {weekday} {hour}:00", mins, metrics["MLP (128, 64)"]["MAE_min"])
    if "pred" in st.session_state:
        route, mins, mae = st.session_state.pred
        st.metric(f"Predicted trip time: {route}", f"{mins:.1f} minutes")
        st.caption(f"On test trips this model is off by {mae:.1f} minutes on average. It uses the usual distance for this zone pair.")

with tab_anom:
    st.write("Isolation Forest flags *unusual* trips (never called fraud: there are no fraud labels).")
    st.caption("Uses up to 100,000 trips that match the sidebar filters.")
    @st.cache_data(show_spinner="Scoring trips...")
    def anom(where, values):
        from ml.models import anomalies
        return anomalies(base, where=where, params=values)
    if st.button("Run anomaly detection", type="primary"): st.session_state.anom_on = True
    if st.session_state.get("anom_on"):
        try: flagged, plot, typical, inj = anom(WHERE, tuple(params))
        except ValueError as e: st.info(f"Not enough data: {e}."); st.stop()
        st.metric("Synthetic injection test", f"{inj['detected_in_top_1pct']}/100 fake odd trips in top 1%")
        show(anomaly_scatter(plot))
        st.dataframe(flagged, width="stretch")
        rows = flagged.head(20).reset_index(drop=True)
        pick = st.selectbox("Trip to explain", range(len(rows)), format_func=lambda i:
            f"{i+1}. {rows.pickup_zone[i]} to {rows.dropoff_zone[i]}: {rows.trip_distance[i]:.1f} mi, {rows.duration_min[i]:.0f} min, ${rows.fare_amount[i]:.0f}")
        trip = rows.loc[pick].drop("anomaly_score").to_dict()
        explain_button(f"anom{pick}", "Explain in business terms why this one trip is unusual compared with typical values, "
                       "and what a manager could check.", json.dumps({"trip": trip, "typical_median": typical}, default=str))
