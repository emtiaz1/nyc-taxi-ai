"""Exploratory analysis for the Explore tab: cleaning steps, distributions,
correlation and findings. DuckDB does all the maths on every filtered trip, no AI."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from viz import charts as V

MEASURES = {"fare_amount": ("Fare (USD)", "ভাড়া (USD)"), "total_amount": ("Total paid (USD)", "মোট পেমেন্ট (USD)"),
    "tip_amount": ("Tip (USD)", "Tip (USD)"), "trip_distance": ("Distance (miles)", "দূরত্ব (মাইল)"),
    "duration_min": ("Duration (min)", "সময় (মিনিট)"), "speed_mph": ("Speed (mph)", "গতি (mph)"),
    "passenger_count": ("Passengers", "যাত্রী")}
AIRPORT = "(coalesce(pickup_zone,'') ILIKE '%airport%' OR coalesce(dropoff_zone,'') ILIKE '%airport%')"

TITLES_BN = {"Airport trips": "Airport এর ট্রিপ", "Top 10 zones": "সেরা ১০ zone", "Slowest hour": "সবচেয়ে ধীর সময়",
    "Weekend vs weekday": "Weekend বনাম weekday", "Busiest day": "সবচেয়ে ব্যস্ত দিন", "Best tips": "সবচেয়ে বেশি tip", "Short trips": "ছোট ট্রিপ", "Cash": "Cash"}

def name(col, lang="en"): return MEASURES[col][lang == "bn"]

# ---- numbers ----------------------------------------------------------------
def distribution(con, where, params, col, bins=50):
    """Histogram and summary of one column. The chart stops at the 99th percentile,
    the summary uses every trip."""
    assert col in MEASURES
    s = con.execute(f"""SELECT count({col}) n, avg({col}) mean, median({col}) median, stddev_samp({col}) sd, min({col}) low,
        quantile_cont({col},0.25) q1, quantile_cont({col},0.75) q3, quantile_cont({col},0.99) p99, max({col}) high,
        skewness({col}) skew FROM trips WHERE {where}""", params).fetchdf().iloc[0]
    low, high = float(s["low"]), float(s["p99"])
    width = (high - low) / bins or 1.0
    h = con.execute(f"""SELECT least(floor(({col} - {low}) / {width}), {bins - 1}) AS b, count(*) trips
        FROM trips WHERE {where} AND {col} <= {high} GROUP BY 1 ORDER BY 1""", params).fetchdf()
    h["value"] = low + (h["b"] + 0.5) * width
    return s, h[["value", "trips"]], width

def correlation(con, where, params):
    """Pearson r between every pair of measures."""
    cols = list(MEASURES)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    row = con.execute("SELECT " + ", ".join(f"corr({a},{b})" for a, b in pairs) + f" FROM trips WHERE {where}", params).fetchone()
    m = pd.DataFrame(1.0, index=cols, columns=cols)
    for (a, b), r in zip(pairs, row): m.loc[a, b] = m.loc[b, a] = r if r is not None else float("nan")
    return m

def by_hour(con, where, params):
    """Speed, tip rate and price per mile for each hour, weekdays and weekends apart."""
    return con.execute(f"""SELECT pickup_hour, is_weekend, count(*) trips, sum(trip_distance)/(sum(duration_min)/60) mph,
        100*sum(tip_amount) FILTER (WHERE payment_label='Credit card')/nullif(sum(fare_amount) FILTER (WHERE payment_label='Credit card'),0) tip_pct,
        sum(total_amount)/sum(trip_distance) per_mile FROM trips WHERE {where} GROUP BY 1,2 ORDER BY 1,2""", params).fetchdf()

def fare_points(con, where, params, n=4000):
    """A fixed random sample of trips for the scatter chart."""
    return con.execute(f"""SELECT trip_distance, fare_amount, rate_label FROM trips WHERE {where}
        ORDER BY hash(pickup_time, dropoff_time) LIMIT {int(n)}""", params).fetchdf()

def findings(con, where, params):
    """Main findings for the filtered trips: [(key, value, english, bangla)]. Skips what the filters leave empty."""
    out, run = [], lambda sql: con.execute(sql, params).fetchdf()
    a = run(f"""SELECT 100*avg(CASE WHEN {AIRPORT} THEN 1 ELSE 0 END) trips, 100*sum(CASE WHEN {AIRPORT} THEN total_amount ELSE 0 END)/nullif(sum(total_amount),0) money,
        100*avg(CASE WHEN trip_distance < 2 THEN 1 ELSE 0 END) short, 100*avg(CASE WHEN payment_label='Cash' THEN 1 ELSE 0 END) cash
        FROM trips WHERE {where}""").iloc[0]
    if a["trips"] > 0:
        out.append(("Airport trips", f"{a['money']:.0f}% of revenue", f"Airport trips are {a['trips']:.1f}% of all trips and {a['money']:.1f}% of the revenue.",
                    f"Airport এর ট্রিপ মোট ট্রিপের {a['trips']:.1f}%, আর মোট আয়ের {a['money']:.1f}%।"))
    z = run(f"SELECT coalesce(pickup_zone,'Unknown') pickup_zone, count(*) n FROM trips WHERE {where} GROUP BY 1 ORDER BY 2 DESC")
    if len(z) > 10:
        top = 100 * z["n"].head(10).sum() / z["n"].sum()
        out.append(("Top 10 zones", f"{top:.0f}% of trips", f"{top:.1f}% of trips start in just 10 of {len(z)} zones. {z['pickup_zone'].iloc[0]} is first.",
                    f"{len(z)}টি zone এর মধ্যে মাত্র ১০টি থেকে {top:.1f}% ট্রিপ শুরু হয়। সবার আগে {z['pickup_zone'].iloc[0]}।"))
    h = run(f"SELECT pickup_hour, sum(trip_distance)/(sum(duration_min)/60) mph, count(*) n FROM trips WHERE {where} GROUP BY 1 HAVING count(*) >= 100")
    if len(h) > 1:
        slow, fast = h.loc[h["mph"].idxmin()], h.loc[h["mph"].idxmax()]
        out.append(("Slowest hour", f"{int(slow['pickup_hour'])}:00, {slow['mph']:.1f} mph", f"Traffic is slowest at {int(slow['pickup_hour'])}:00 ({slow['mph']:.1f} mph) and fastest at {int(fast['pickup_hour'])}:00 ({fast['mph']:.1f} mph).",
                    f"সবচেয়ে ধীর {int(slow['pickup_hour'])}:00 টায় ({slow['mph']:.1f} mph), সবচেয়ে দ্রুত {int(fast['pickup_hour'])}:00 টায় ({fast['mph']:.1f} mph)।"))
    d = run(f"SELECT pickup_date, any_value(is_weekend) weekend, count(*) n FROM trips WHERE {where} GROUP BY 1")
    we, wd = d.loc[d["weekend"], "n"].mean(), d.loc[~d["weekend"], "n"].mean()
    if we > 0 and wd > 0:
        gap = 100 * (we - wd) / wd; more = gap >= 0
        out.append(("Weekend vs weekday", f"{gap:+.0f}% trips a day", f"A weekend day has {abs(gap):.1f}% {'more' if more else 'fewer'} trips than a weekday ({we:,.0f} against {wd:,.0f}).",
                    f"Weekend এর একদিনে weekday এর চেয়ে {abs(gap):.1f}% {'বেশি' if more else 'কম'} ট্রিপ হয় ({we:,.0f} বনাম {wd:,.0f})।"))
    if len(d) > 1:
        hi, lo = d.loc[d["n"].idxmax()], d.loc[d["n"].idxmin()]; day = lambda x: pd.Timestamp(x).strftime("%d %b")
        out.append(("Busiest day", f"{day(hi['pickup_date'])}", f"{day(hi['pickup_date'])} was the busiest day with {hi['n']:,} trips. {day(lo['pickup_date'])} was the quietest with {lo['n']:,}.",
                    f"সবচেয়ে ব্যস্ত দিন {day(hi['pickup_date'])}, {hi['n']:,}টি ট্রিপ। সবচেয়ে কম {day(lo['pickup_date'])}, {lo['n']:,}টি।"))
    t = run(f"""SELECT pickup_hour, 100*sum(tip_amount)/nullif(sum(fare_amount),0) tip FROM trips WHERE {where} AND payment_label='Credit card' GROUP BY 1 HAVING count(*) >= 100""").dropna()
    if len(t) > 1:
        hi, lo = t.loc[t["tip"].idxmax()], t.loc[t["tip"].idxmin()]
        out.append(("Best tips", f"{int(hi['pickup_hour'])}:00, {hi['tip']:.0f}%", f"Card tips are highest at {int(hi['pickup_hour'])}:00 ({hi['tip']:.1f}% of the fare) and lowest at {int(lo['pickup_hour'])}:00 ({lo['tip']:.1f}%). Cash tips are not recorded.",
                    f"Card এ tip সবচেয়ে বেশি {int(hi['pickup_hour'])}:00 টায় (ভাড়ার {hi['tip']:.1f}%), সবচেয়ে কম {int(lo['pickup_hour'])}:00 টায় ({lo['tip']:.1f}%)। Cash tip ডেটায় নেই।"))
    out.append(("Short trips", f"{a['short']:.0f}% under 2 miles", f"{a['short']:.1f}% of trips are shorter than 2 miles.", f"{a['short']:.1f}% ট্রিপ ২ মাইলের কম।"))
    out.append(("Cash", f"{a['cash']:.0f}% of trips", f"{a['cash']:.1f}% of trips are marked as paid in cash.", f"{a['cash']:.1f}% ট্রিপে cash লেখা আছে।"))
    return out

# ---- charts -----------------------------------------------------------------
def cleaning_chart(steps):
    """Waterfall from the raw file to the clean table."""
    y = [steps["left"].iloc[0]] + [-n for n in steps["removed"].iloc[1:]] + [0]
    fig = go.Figure(go.Waterfall(x=list(steps["step"]) + ["Clean trips"], y=y, measure=["absolute"] + ["relative"] * (len(steps) - 1) + ["total"],
        text=[f"{steps['left'].iloc[0]:,}"] + [f"-{n:,}" for n in steps["removed"].iloc[1:]] + [f"{steps['left'].iloc[-1]:,}"], textposition="outside",
        decreasing=dict(marker_color="#F87171"), totals=dict(marker_color=V.COLORS["trips"]), connector=dict(line=dict(color="#64748B", width=1))))
    low = steps["left"].iloc[-1]; top = steps["left"].iloc[0]
    # The bars start above zero, or the removed rows would be too thin to see.
    fig.update_layout(title="From raw file to clean trips", yaxis=dict(title="Rows (axis does not start at 0)", range=[max(0, low - 1.2 * (top - low + 1)), top + 0.25 * (top - low + 1)]), height=430)
    return fig

def missing_chart(profile):
    d = profile.assign(missing=profile["missing_pct"].astype(float)).query("missing > 0").sort_values("missing")
    fig = px.bar(d, x="missing", y="column_name", orientation="h", text=d["missing"].map("{:.1f}%".format), color_discrete_sequence=[V.COLORS["fare"]],
                 title="Missing values in the raw file", labels={"missing": "Missing (%)", "column_name": "Column"})
    return fig.update_layout(height=120 + 36 * max(1, len(d)))

def distribution_chart(s, h, width, col, lang="en"):
    fig = go.Figure(go.Bar(x=h["value"], y=h["trips"], width=width, marker_color=V.COLORS["trips"], name="Trips",
                           hovertemplate="%{x:.1f}<br>%{y:,} trips<extra></extra>"))
    for value, text, color, side in ((s["median"], "median", V.COLORS["fare"], "top left"), (s["mean"], "average", "#F472B6", "top right")):
        fig.add_vline(x=float(value), line=dict(color=color, width=2, dash="dash"), annotation=dict(text=f"{text} {value:,.1f}", font_color=color), annotation_position=side)
    return fig.update_layout(title=name(col, lang), xaxis_title=name(col, lang), yaxis_title="Trips", bargap=0.02, height=400, showlegend=False)

def correlation_chart(m, lang="en"):
    names = [name(c, lang) for c in m.index]
    fig = go.Figure(go.Heatmap(z=m.values, x=names, y=names, zmin=-1, zmax=1, colorscale=[[0, "#DC2626"], [0.5, "#1E293B" if V.TEMPLATE == "plotly_dark" else "#F8FAFC"], [1, "#0D9488"]],
        text=[[f"{v:.2f}".replace("-0.00", "0.00") for v in row] for row in m.values], texttemplate="%{text}", colorbar_title="r", xgap=2, ygap=2, hovertemplate="%{y} and %{x}: r = %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return fig.update_layout(title="Correlation (Pearson r)", height=480)

def fare_chart(points):
    fig = px.scatter(points, x="trip_distance", y="fare_amount", color="rate_label", opacity=0.55, title=f"Fare and distance ({len(points):,} random trips)",
        labels={"trip_distance": "Distance (miles)", "fare_amount": "Fare (USD)", "rate_label": "Rate"}, category_orders={"rate_label": ["Standard", "JFK", "Newark", "Nassau/Westchester", "Negotiated", "Group ride", "Other"]},
        color_discrete_map={"Standard": V.COLORS["trips"], "JFK": V.COLORS["fare"], "Newark": "#F472B6", "Nassau/Westchester": "#A78BFA", "Negotiated": "#FB923C", "Group ride": "#38BDF8", "Other": "#94A3B8"})
    fig.update_traces(marker_size=5)
    return fig.update_layout(height=460)

def hour_chart(hours, col, title, unit):
    d = hours.assign(day=hours["is_weekend"].map({True: "Weekend", False: "Weekday"}))
    fig = px.line(d, x="pickup_hour", y=col, color="day", markers=True, title=title, labels={"pickup_hour": "Pickup hour", col: unit, "day": ""},
                  color_discrete_map={"Weekday": V.COLORS["trips"], "Weekend": V.COLORS["fare"]})
    return fig.update_layout(height=380, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
