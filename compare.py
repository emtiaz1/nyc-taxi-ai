"""Compare two groups, look up one route, and show busy zones hour by hour.
Everything comes from DuckDB on every filtered trip. No AI calls here; the app can
send ai_table() to the LLM when the user asks for an explanation."""
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from viz import charts as V

A_COLOR, B_COLOR = "#14B8A6", "#F59E0B"
AIRPORT = "(coalesce(pickup_zone,'') ILIKE '%airport%' OR coalesce(dropoff_zone,'') ILIKE '%airport%')"
KINDS = {"borough": ("Pickup borough", "পিকআপ বরো"), "zone": ("Pickup zone", "পিকআপ zone"), "daytype": ("Weekday or weekend", "Weekday বা weekend"),
         "weekday": ("Day of the week", "সপ্তাহের বার"), "time": ("Time of day", "দিনের সময়"), "payment": ("Payment type", "পেমেন্টের ধরন"),
         "airport": ("Airport or other", "Airport বা অন্য"), "dates": ("Two date ranges", "দুটি তারিখের সীমা")}
FIXED = {   # choices that never change: name -> SQL condition
    "daytype": {"Weekday": "NOT is_weekend", "Weekend": "is_weekend"},
    "weekday": {d: f"weekday = {i}" for i, d in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])},
    "time": {"Morning (6 to 11)": "pickup_hour BETWEEN 6 AND 11", "Afternoon (12 to 16)": "pickup_hour BETWEEN 12 AND 16",
             "Evening (17 to 21)": "pickup_hour BETWEEN 17 AND 21", "Night (22 to 5)": "(pickup_hour >= 22 OR pickup_hour <= 5)"},
    "airport": {"Airport trips": AIRPORT, "Other trips": f"NOT {AIRPORT}"}}
COLUMN = {"borough": "pickup_borough", "zone": "pickup_zone", "payment": "payment_label"}

# key: (English, Bangla, how to print, column for the spread or None)
MEASURES = {"per_day": ("Trips a day", "দিনে ট্রিপ", "{:,.0f}", None), "revenue_day": ("Revenue a day", "দিনে আয়", "${:,.0f}", None),
    "fare": ("Average fare", "গড় ভাড়া", "${:,.2f}", "fare_amount"), "total": ("Average total paid", "গড় মোট পেমেন্ট", "${:,.2f}", "total_amount"),
    "minutes": ("Average time (min)", "গড় সময় (মিনিট)", "{:,.1f}", "duration_min"), "miles": ("Average distance (miles)", "গড় দূরত্ব (মাইল)", "{:,.2f}", "trip_distance"),
    "mph": ("Speed (mph)", "গতি (mph)", "{:,.1f}", None), "per_mile": ("Price per mile", "প্রতি মাইলে খরচ", "${:,.2f}", None),
    "tip": ("Card tip (% of fare)", "Card tip (ভাড়ার %)", "{:,.1f}%", None)}
def title(key, lang="en"): return MEASURES[key][lang == "bn"]
def shown(key, x): return "-" if x is None or pd.isna(x) else MEASURES[key][2].format(x)

def condition(kind, choice):
    """SQL condition and its parameters for one group."""
    if kind in FIXED: return FIXED[kind][choice], []
    if kind == "dates": return "pickup_date BETWEEN ? AND ?", [str(choice[0]), str(choice[1])]
    return f"{COLUMN[kind]} = ?", [choice]

def choices(con, where, params, kind):
    if kind in FIXED: return list(FIXED[kind])
    c = COLUMN[kind]
    return con.execute(f"SELECT {c} FROM trips WHERE {where} AND {c} IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC", params).fetchdf()[c].tolist()

def group_numbers(con, where, params, kind, choice):
    """All measures for one group, as a dict. trips = 0 when the group is empty."""
    sql, extra = condition(kind, choice)
    spread = ", ".join(f"stddev_samp({m[3]}) AS sd_{k}" for k, m in MEASURES.items() if m[3])
    return con.execute(f"""SELECT count(*) trips, count(*)/nullif(count(DISTINCT pickup_date),0) per_day, sum(total_amount)/nullif(count(DISTINCT pickup_date),0) revenue_day,
        avg(fare_amount) fare, avg(total_amount) total, avg(duration_min) AS minutes, avg(trip_distance) miles,
        sum(trip_distance)/nullif(sum(duration_min)/60,0) mph, sum(total_amount)/nullif(sum(trip_distance),0) per_mile,
        100*sum(tip_amount) FILTER (WHERE payment_label='Credit card')/nullif(sum(fare_amount) FILTER (WHERE payment_label='Credit card'),0) tip, {spread}
        FROM trips WHERE {where} AND {sql}""", list(params) + extra).fetchdf().iloc[0].to_dict()

def hour_share(con, where, params, kind, choice):
    """Share of the group's trips in each hour, so a big and a small group can be compared."""
    sql, extra = condition(kind, choice)
    d = con.execute(f"SELECT pickup_hour, count(*) n FROM trips WHERE {where} AND {sql} GROUP BY 1", list(params) + extra).fetchdf()
    n = d.set_index("pickup_hour")["n"].reindex(range(24), fill_value=0)
    return (100 * n / max(1, n.sum())).tolist()

def compare(a, b):
    """One row per measure: both values, % difference against B, Cohen's d and Welch's t."""
    rows = []
    for k, m in MEASURES.items():
        x, y = a[k], b[k]
        ok = not (pd.isna(x) or pd.isna(y) or y == 0)
        d = t = None
        if ok and m[3] and min(a["trips"], b["trips"]) > 1:
            va, vb = a[f"sd_{k}"] ** 2, b[f"sd_{k}"] ** 2
            pooled = math.sqrt(((a["trips"] - 1) * va + (b["trips"] - 1) * vb) / (a["trips"] + b["trips"] - 2))
            se = math.sqrt(va / a["trips"] + vb / b["trips"])
            d, t = (x - y) / pooled if pooled else None, (x - y) / se if se else None
        rows.append({"key": k, "a": x, "b": y, "diff": 100 * (x - y) / y if ok else None, "d": d, "t": t})
    return pd.DataFrame(rows)

def size_word(d, lang="en"):
    if d is None or pd.isna(d): return ""
    i = sum(abs(d) >= x for x in (0.2, 0.5, 0.8))
    return (["very small", "small", "medium", "large"], ["খুব কম", "কম", "মাঝারি", "বড়"])[lang == "bn"][i]

def summary(table, a_name, b_name, lang="en", top=4):
    """The biggest differences in plain words. Written by rules, not by AI."""
    t = table.dropna(subset=["diff"]); t = t.loc[t["diff"].abs().sort_values(ascending=False).index]
    out, bn = [], lang == "bn"
    for r in t[t["diff"].abs() >= 1].head(top).itertuples():
        x, y, name = shown(r.key, r.a), shown(r.key, r.b), title(r.key, lang)
        big, small = (a_name, b_name) if r.diff > 0 else (b_name, a_name)
        times = max(r.a, r.b) / min(r.a, r.b) if min(r.a, r.b) > 0 else 0
        if times >= 2:      # "7.6 times" reads better than "656% higher"
            out.append(f"{name}: {big} has {times:.1f} times as much as {small} ({x} for {a_name}, {y} for {b_name})." if not bn else f"{name}: {small} এর {times:.1f} গুণ {big} এ ({a_name} {x}, {b_name} {y})।")
        else:
            word = ("higher" if r.diff > 0 else "lower") if not bn else ("বেশি" if r.diff > 0 else "কম")
            out.append(f"{name}: {a_name} is {abs(r.diff):.1f}% {word} than {b_name} ({x} against {y})." if not bn else f"{name}: {b_name} এর চেয়ে {a_name} এ {abs(r.diff):.1f}% {word} ({x} বনাম {y})।")
    same = [title(k, lang) for k in t.loc[t["diff"].abs() < 1, "key"]]
    if same: out.append(("About the same: " if not bn else "প্রায় একই: ") + ", ".join(same) + ("." if not bn else "।"))
    return out

AI_TASK = ("Compare the two groups of taxi trips for a manager: the main difference, what is similar, and one thing to check or do. "
           "Difference is group A against group B. Size says how big a difference is next to the normal spread of trips; do not stress very small ones.")
def ai_table(table, a_name, b_name):
    """The comparison as CSV for the LLM, with the same rounded numbers the page shows."""
    return pd.DataFrame({"measure": [title(k) for k in table["key"]], f"A: {a_name}": [shown(k, x) for k, x in zip(table["key"], table["a"])],
        f"B: {b_name}": [shown(k, x) for k, x in zip(table["key"], table["b"])], "difference": ["-" if pd.isna(x) else f"{x:+.1f}%" for x in table["diff"]],
        "size": [size_word(d) or "not measured" for d in table["d"]]}).to_csv(index=False)

def difference_chart(table, a_name, b_name, lang="en"):
    # Trips and revenue a day depend on how big the group is and would squeeze the rest.
    d = table.dropna(subset=["diff"]); d = d[~d["key"].isin(["per_day", "revenue_day"])].iloc[::-1]
    fig = go.Figure(go.Bar(x=d["diff"], y=[title(k, lang) for k in d["key"]], orientation="h", text=d["diff"].map("{:+.1f}%".format), textposition="outside", cliponaxis=False,
                           marker_color=np.where(d["diff"] >= 0, A_COLOR, "#F87171").tolist(), hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    wide = max(10.0, float(d["diff"].abs().max())) * 1.3 if len(d) else 10
    fig.add_vline(x=0, line_color="#94A3B8")
    return fig.update_layout(title=f"One average trip: {a_name} compared with {b_name}", xaxis=dict(title="Difference (%)", range=[-wide, wide]), height=430)

def share_chart(a_share, b_share, a_name, b_name):
    fig = go.Figure()
    for y, n, c in ((a_share, a_name, A_COLOR), (b_share, b_name, B_COLOR)):
        fig.add_trace(go.Scatter(x=list(range(24)), y=y, name=n, mode="lines+markers", line=dict(color=c, width=2.5)))
    return fig.update_layout(title="When do the trips happen?", xaxis_title="Pickup hour", yaxis_title="Share of the group's trips (%)", height=390,
                             legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))

# ---- one route --------------------------------------------------------------
MIN_HOUR_TRIPS = 20
def route(con, where, params, start, end):
    """Typical cost and time from one zone to another, and the same for each hour."""
    args, w = list(params) + [start, end], f"{where} AND pickup_zone = ? AND dropoff_zone = ?"
    s = con.execute(f"""SELECT count(*) trips, median(total_amount) total, median(fare_amount) fare, median(duration_min) AS minutes, median(trip_distance) miles,
        quantile_cont(duration_min,0.1) low, quantile_cont(duration_min,0.9) high FROM trips WHERE {w}""", args).fetchdf().iloc[0].to_dict()
    h = con.execute(f"SELECT pickup_hour, count(*) trips, median(duration_min) AS minutes, median(total_amount) total FROM trips WHERE {w} GROUP BY 1 HAVING count(*) >= {MIN_HOUR_TRIPS} ORDER BY 1", args).fetchdf()
    return s, h

def destinations(con, where, params, start, n=10):
    return con.execute(f"""SELECT dropoff_zone, count(*) trips, median(duration_min) AS minutes, median(total_amount) total FROM trips
        WHERE {where} AND pickup_zone = ? AND dropoff_zone IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT {int(n)}""", list(params) + [start]).fetchdf()

def route_chart(h, start, end):
    colors = [A_COLOR] * len(h)
    colors[int(h["minutes"].to_numpy().argmin())], colors[int(h["minutes"].to_numpy().argmax())] = "#4ADE80", "#F87171"
    fig = go.Figure(go.Bar(x=h["pickup_hour"], y=h["minutes"], marker_color=colors, customdata=h[["trips", "total"]],
                           hovertemplate="%{x}:00<br>%{y:.0f} min<br>$%{customdata[1]:.2f}<br>%{customdata[0]:,} trips<extra></extra>"))
    return fig.update_layout(title=f"{start} to {end}: typical time by hour", xaxis=dict(title="Pickup hour", dtick=1), yaxis_title="Median time (min)", height=390)

# ---- busy zones by hour -----------------------------------------------------
def busy_zones(con, where, params):
    """Average trips a day for every zone and hour. Zones without a trip in an hour get 0."""
    d = con.execute(f"""SELECT pu_zone_id AS zone_id, any_value(pickup_zone) pickup_zone, pickup_hour, count(*) n FROM trips WHERE {where} GROUP BY 1,3""", params).fetchdf()
    days = con.execute(f"SELECT count(DISTINCT pickup_date) FROM trips WHERE {where}", params).fetchone()[0]
    hours = sorted(d["pickup_hour"].unique()); names = d.groupby("zone_id")["pickup_zone"].first()
    grid = d.pivot(index="zone_id", columns="pickup_hour", values="n").reindex(columns=hours).fillna(0) / max(1, days)
    return grid, names

def busy_map(grid, names, geojson, dark=True, start=None):
    """Map with a play button, one frame per hour. The colors mean the same in every hour."""
    low, high = -1.0, max(1.0, math.log10(max(1.0, float(grid.to_numpy().max()))))
    ticks = list(range(-1, int(high) + 1)); hours = list(grid.columns); start = hours.index(start) if start in hours else 0
    z = lambda h: np.log10(grid[h].clip(lower=0.1)).round(3)
    data = lambda h: np.column_stack([names.reindex(grid.index).fillna("Unknown"), grid[h].round(1)])
    tip = "<b>%{customdata[0]}</b><br>%{customdata[1]:,.1f} trips in this hour on an average day<extra></extra>"
    scale = [[0, "#1E3A8A"], [0.45, "#0EA5B7"], [0.75, "#A3E635"], [1, "#FDE047"]] if dark else [[0, "#E0F2F1"], [0.5, "#14B8A6"], [1, "#B45309"]]
    first = hours[start]
    fig = go.Figure(go.Choroplethmap(geojson=geojson, locations=grid.index, z=z(first), zmin=low, zmax=high, colorscale=scale, customdata=data(first), hovertemplate=tip,
        marker=dict(opacity=0.72, line=dict(color="#0B1220" if dark else "#94A3B8", width=0.5)), colorbar=dict(title="Trips a day", tickvals=ticks, ticktext=[f"{10.0**t:g}" for t in ticks])),
        frames=[go.Frame(name=str(h), data=[go.Choroplethmap(z=z(h), customdata=data(h))]) for h in hours])
    step = dict(frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))
    fig.update_layout(title="Pickups in each hour", height=700, margin=dict(l=0, r=0, b=0),
        map=dict(style="carto-darkmatter" if dark else "carto-positron", center=dict(lat=40.72, lon=-73.94), zoom=9.4),
        sliders=[dict(active=start, x=0.12, len=0.86, y=0, pad=dict(t=30), currentvalue=dict(prefix="Hour: ", suffix=":00"),
                      steps=[dict(label=str(h), method="animate", args=[[str(h)], step]) for h in hours])],
        updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="top", pad=dict(t=45), showactive=False, bgcolor="#14B8A6", font=dict(color="#0B1220"),
            buttons=[dict(label="▶", method="animate", args=[None, dict(frame=dict(duration=900, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                     dict(label="❚❚", method="animate", args=[[None], step])])])
    return fig
