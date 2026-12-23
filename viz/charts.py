"""The six charts sir asked for, plus auto chart picking for AI answers."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
pio.templates.default = "plotly_dark"

COLORS = {"trips": "#14B8A6", "fare": "#FACC15", "revenue": "#38BDF8", "duration": "#A78BFA"}
TEMPLATE = "plotly_dark"
SCALE = [[0, "#0B1220"], [0.5, "#0F766E"], [1, "#FACC15"]]   # navy -> teal -> yellow
MAP_BG, MAP_LINE = "#0B1220", "#475569"     # map background and zone borders

def set_theme(name):
    """Dark/light switch for charts. Call it before drawing anything."""
    global TEMPLATE, SCALE, MAP_BG, MAP_LINE
    if name == "light":
        TEMPLATE = "plotly_white"
        MAP_BG, MAP_LINE = "#FFFFFF", "#94A3B8"
        SCALE = [[0, "#E0F2F1"], [0.5, "#14B8A6"], [1, "#B45309"]]
        COLORS.update(fare="#D97706", revenue="#0284C7", duration="#7C3AED")
    else:
        TEMPLATE = "plotly_dark"
        MAP_BG, MAP_LINE = "#0B1220", "#475569"
        SCALE = [[0, "#0B1220"], [0.5, "#0F766E"], [1, "#FACC15"]]
        COLORS.update(fare="#FACC15", revenue="#38BDF8", duration="#A78BFA")
    pio.templates.default = TEMPLATE
    return TEMPLATE

LABELS = {"trips": "Trips", "avg_total": "Average total (USD)", "median_duration": "Median duration (min)",
    "pickup_borough": "Pickup borough", "dropoff_borough": "Drop-off borough", "pickup_zone": "Pickup zone",
    "payment_label": "Payment type", "fare_amount": "Fare (USD)", "pickup_hour": "Pickup hour", "pickup_date": "Date",
    "weekday": "Weekday", "avg_duration_min": "Average duration (min)", "revenue": "Revenue (USD)", "avg_fare": "Average fare (USD)"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PAY_COLORS = {"Credit card": "#14B8A6", "Cash": "#FACC15", "Other": "#94a3b8", "No charge": "#d97706",
              "Dispute": "#dc2626", "Unknown": "#7c3aed", "Voided trip": "#475569"}

def label(col):
    """Make column names readable, even weird ones from AI results."""
    return LABELS.get(col, str(col).replace("_", " ").capitalize())

def dual_axis_line(df):
    """Chart 1: trips per day + average fare on the second axis."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["pickup_date"], y=df["trips"], name="Trips", line=dict(color=COLORS["trips"])))
    fig.add_trace(go.Scatter(x=df["pickup_date"], y=df["avg_fare"], name="Avg fare (USD)",
                             yaxis="y2", line=dict(color=COLORS["fare"])))
    fig.update_layout(title="Trips and average fare per day", xaxis_title="Date",
        yaxis=dict(title="Trips"), yaxis2=dict(title="Avg fare (USD)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    return fig

MAP_VIEWS = {"New York City": (40.72, -73.94, 9.4), "Manhattan": (40.765, -73.975, 11), "World": (25, -40, 0.6)}

def zone_map_dark(df, geojson, metric="trips", view="New York City"):
    """Dark theme: zones over a real street map. The five highest zones get a white edge."""
    d = df.dropna(subset=["zone_id"]).sort_values(metric).reset_index(drop=True)
    lat, lon, zoom = MAP_VIEWS[view]
    if metric == "trips":
        # Log colors: Manhattan has 1,000 times more trips than some zones and would hide the rest.
        color = np.log10(d[metric].clip(lower=1)); low, high = 0.0, max(1.0, float(color.max()))
        ticks = list(range(int(high) + 1)); names = [f"{10**t:,}" for t in ticks]; bar = dict(tickvals=ticks, ticktext=names)
    else:
        color = d[metric]; steady = d.loc[d["trips"] >= 100, metric] if (d["trips"] >= 100).any() else d[metric]
        low, high, bar = float(steady.quantile(0.02)), float(steady.quantile(0.98)), {}
    top = d.index >= len(d) - 5
    fig = go.Figure(go.Choroplethmap(geojson=geojson, locations=d["zone_id"], z=color, zmin=low, zmax=high,
        colorscale=[[0, "#1E40AF"], [0.45, "#0EA5B7"], [0.75, "#A3E635"], [1, "#FDE047"]],
        marker=dict(opacity=0.72, line=dict(color=np.where(top, "#FFFFFF", "#0B1220").tolist(), width=np.where(top, 3, 0.6).tolist())),
        customdata=d[["pickup_zone", "trips", "avg_total", "median_duration"]], colorbar=dict(title=label(metric), **bar),
        hovertemplate="<b>%{customdata[0]}</b><br>Trips: %{customdata[1]:,}<br>Average total: $%{customdata[2]:.2f}<br>Median time: %{customdata[3]:.1f} min<extra></extra>"))
    return fig.update_layout(title=f"{label(metric)} by pickup zone", height=640, margin=dict(l=0, r=0, b=0),
                             map=dict(style="carto-darkmatter", center=dict(lat=lat, lon=lon), zoom=zoom))

def zone_map(df, geojson, metric="trips"):
    """Chart 2: pickup zone map. Needs zone_id, pickup_zone, metric."""
    fig = px.choropleth_map(df, geojson=geojson, locations="zone_id", color=metric, hover_name="pickup_zone",
        color_continuous_scale=SCALE, zoom=9, center={"lat": 40.70, "lon": -73.94},
        opacity=0.9, title=f"{label(metric)} by pickup zone", labels={metric: label(metric)})
    fig.update_traces(marker_line=dict(color=MAP_LINE, width=0.7))
    # No street map, so one big box behind the zones gives a color that fits the theme.
    box = {"type": "Polygon", "coordinates": [[[-90, 25], [-58, 25], [-58, 55], [-90, 55], [-90, 25]]]}
    fig.update_layout(height=600, margin=dict(l=0, r=0, b=0), map=dict(style="white-bg",
        layers=[dict(sourcetype="geojson", source=box, type="fill", color=MAP_BG, below="traces")]))
    return fig

def zone_chart(df, metric="trips"):
    """Top zones as bars, next to the map (or alone if shapes fail to load)."""
    d = df.sort_values(metric).tail(20)
    fig = px.bar(d, x=metric, y="pickup_zone", orientation="h", color_discrete_sequence=[COLORS["trips"]],
                 title=f"{label(metric)}: 20 busiest pickup zones")
    fig.update_layout(yaxis_title="Pickup zone", xaxis_title=label(metric), height=560); fig.update_yaxes(dtick=1)
    return fig

def heatmap(df):
    """Chart 3: weekday x hour heatmap."""
    piv = df.pivot(index="weekday", columns="pickup_hour", values="trips").fillna(0)
    piv.index = [DAYS[int(i)] for i in piv.index]
    fig = px.imshow(piv, labels=dict(x="Hour of day", y="Weekday", color="Trips per day"),
                    title="Average trips per day, by weekday and hour", color_continuous_scale=SCALE, aspect="auto")
    return fig

def box_plot(df, by="pickup_borough"):
    """Chart 4: fare box plot. Display sample only (8k rows is plenty for a
    box); the KPI numbers above it still come from every filtered trip."""
    from features import chart_sample
    df = chart_sample(df, 8000)
    fig = px.box(df, x=by, y="fare_amount", points=False, title=f"Fare by {label(by).lower()}", labels=LABELS,
                 color_discrete_sequence=[COLORS["fare"]])
    fig.update_yaxes(range=[0, 80]); return fig

def sankey(df):
    """Chart 5: borough to borough Sankey."""
    # Pickups left, drop-offs right. Otherwise same-borough trips loop back ugly.
    d = df.dropna(subset=["pickup_borough", "dropoff_borough"])
    left, right = sorted(d["pickup_borough"].unique()), sorted(d["dropoff_borough"].unique())
    pu, do = {b: i for i, b in enumerate(left)}, {b: len(left) + i for i, b in enumerate(right)}
    tone = dict(zip(sorted(set(left) | set(right)), ["#2563eb", "#d97706", "#059669", "#7c3aed", "#dc2626", "#0891b2", "#94a3b8", "#475569"]))
    soft = lambda h: f"rgba({int(h[1:3],16)},{int(h[3:5],16)},{int(h[5:],16)},0.3)"
    fig = go.Figure(go.Sankey(node=dict(label=[f"From {b}" for b in left] + [f"To {b}" for b in right],
                                      color=[tone[b] for b in left + right], pad=15, thickness=18),
        link=dict(source=[pu[x] for x in d["pickup_borough"]],
                  target=[do[x] for x in d["dropoff_borough"]], value=d["trips"],
                  color=[soft(tone[x]) for x in d["pickup_borough"]])))
    fig.update_layout(title="Trip flows: pickup borough to drop-off borough")
    return fig

def stacked_bar(df, x="pickup_borough", color="payment_label", y="trips", place="all boroughs"):
    """Chart 6: stacked bars, boroughs first, zones on drill-down."""
    order = df.groupby(x)[y].sum().sort_values(ascending=False).index.tolist()
    fig = px.bar(df, x=x, y=y, color=color, title=f"Trips by payment type, {place}", barmode="stack", labels=LABELS,
                 category_orders={x: order}, color_discrete_map=PAY_COLORS)
    return fig

def anomaly_scatter(df):
    """Distance vs fare. Every flagged trip is drawn; typical trips are
    sampled for display so the flagged ones are not buried."""
    from features import chart_sample
    if "flagged" in df:
        df = pd.concat([df[df["flagged"]], chart_sample(df[~df["flagged"]], 3000)])
    d = df.assign(status=df["flagged"].map({True: "Unusual", False: "Typical"})).sort_values("flagged")
    return px.scatter(d, x="trip_distance", y="fare_amount", color="status", hover_data=["pickup_zone", "dropoff_zone", "duration_min"],
        color_discrete_map={"Unusual": COLORS["fare"], "Typical": "#94a3b8"}, title="Unusual trips: distance against fare",
        labels={"trip_distance": "Distance (miles)", "fare_amount": "Fare (USD)"})

TIME_COLS = ("pickup_date", "pickup_hour", "weekday", "hour", "day", "date", "month")

def _axes(df):
    """Sort columns into time / category / number. Hour counts as time."""
    time_c = [c for c in df.columns if c.lower() in TIME_COLS or pd.api.types.is_datetime64_any_dtype(df[c])]
    num = [c for c in df.columns if c not in time_c and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    cats = [c for c in df.columns if c not in time_c and c not in num]
    # A yes/no flag next to a real label (zone + is_cheapest) is not a second category.
    labels = [c for c in cats if not pd.api.types.is_bool_dtype(df[c])]
    if labels: cats = labels
    # IDs and rank numbers are numeric but nobody wants them plotted.
    real = [c for c in num if not (c.lower().endswith("_id") or c.lower() in ("rank", "row_number", "rn"))]
    return time_c, cats, real or num

COUNT_WORDS = ("how many", "number of", "count", "busiest", "most trips", "top pickup", "popular", "কতগুলো", "ব্যস্ত")

def pick_metric(num, question="", metric=None):
    """Which number answers the question? The LLM names it (metric); if it did
    not, match words of the question, and leave plain counts for last."""
    if metric in num: return metric
    if len(num) < 2 or not question: return num[0] if num else None
    q = question.lower()
    is_count = lambda c: "trip" in c.lower() and not any(w in c.lower() for w in ("avg", "distance", "per", "pct")) or c.lower() in ("n", "count")
    if any(w in q for w in COUNT_WORDS):
        return next((c for c in num if is_count(c)), num[0])
    words = {w[:5] for w in q.replace("_", " ").replace("?", " ").split() if len(w) > 2}
    score = lambda c: (sum(p[:5] in words for p in c.lower().split("_") if len(p) > 2), not is_count(c))
    return max(num, key=score)      # max keeps the first one on a tie

def chart_frame(df, kind, x):
    """Rows ready to draw: a line runs in time order, weekday 0-6 become names."""
    ordered = pd.api.types.is_numeric_dtype(df[x]) or pd.api.types.is_datetime64_any_dtype(df[x])
    return day_names(df.sort_values(x) if kind == "line" and ordered else df)

def day_names(df):
    """Weekday 0-6 -> Mon-Sun. Nobody reads 'day 6' as Sunday."""
    if df is None or "weekday" not in df or not pd.api.types.is_numeric_dtype(df["weekday"]): return df
    return df.assign(weekday=df["weekday"].map(lambda v: DAYS[int(v)] if pd.notna(v) and 0 <= v <= 6 else str(v)))

def chart_split(df):
    """(x, group) for a result with two keys, like borough and day/night, or None.
    The key with fewer values becomes the colors."""
    if df is None or len(df) < 3: return None
    time_c, _, num = _axes(df)
    keys = time_c + [c for c in df.columns if c not in time_c and not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])]
    if len(keys) != 2 or not num or df.duplicated(keys).any() or not all(df[k].duplicated().any() for k in keys): return None
    x, group = keys if time_c else sorted(keys, key=lambda c: -df[c].nunique())
    if len(time_c) == 2 and df[group].nunique() > df[x].nunique(): x, group = group, x
    return (x, group) if df[group].nunique() <= 8 else None

def choose_chart(df):
    """Simple rules: time+number = line, category+number = bar, and so on.
    One row is not a chart (a single dot says nothing), so it stays a table."""
    if df is None or len(df) < 2 or len(df.columns) < 2: return "table"
    split = chart_split(df)
    if split: return "line" if split[0] in _axes(df)[0] else "bar"
    time_c, cats, num = _axes(df)
    if len(cats) > 1 or not num: return "table"
    if time_c and not cats: return "line"
    if cats: return "bar"
    return "scatter" if len(num) >= 2 else "table"

def chart_columns(df, kind, question="", metric=None):
    """Which x/y auto_chart picked, so exports match. None if nothing fits."""
    time_c, cats, num = _axes(df)
    if kind == "scatter": return (num[0], num[1]) if len(num) >= 2 else None
    split = chart_split(df)
    x = split[0] if split else (time_c + cats + num)[0]
    y = [c for c in num if c != x]
    return (x, pick_metric(y, question, metric)) if y else None

def auto_chart(df, kind=None, question="", metric=None):
    """Draw the chosen chart. None = just show the table."""
    kind = kind or choose_chart(df)
    if kind == "table" or df is None or len(df) == 0: return None
    time_c, cats, num = _axes(df)
    if kind == "scatter" and len(num) >= 2:
        # Points are sampled for display; the table/CSV below keep all rows.
        from features import chart_sample
        sampled = len(df) > 2000
        df = chart_sample(df, 2000)
        return px.scatter(df, x=num[0], y=num[1], hover_name=cats[0] if cats else None,
                          title=f"{label(num[1])} vs {label(num[0]).lower()}" + (" (sampled for display)" if sampled else ""),
                          color_discrete_sequence=[COLORS["trips"]], labels={c: label(c) for c in df.columns})
    picked = chart_columns(df, kind, question, metric)
    if kind not in ("line", "bar") or not picked: return None
    x, y = picked
    split = chart_split(df)
    if split:
        group, d = split[1], day_names(df.sort_values(x) if x in time_c else df)
        if kind == "bar" and d[x].nunique() > 20: d = d[d[x].isin(d.groupby(x)[y].sum().nlargest(20).index)]
        d = d.assign(**{c: d[c].astype(str) for c in (x, group) if c not in time_c or c == group})
        fig = (px.line if kind == "line" else px.bar)(d, x=x, y=y, color=group, title=f"{label(y)} by {label(x).lower()} and {label(group).lower()}",
            labels={c: label(c) for c in df.columns}, color_discrete_sequence=[COLORS["trips"], COLORS["fare"], "#A78BFA", "#F472B6", "#38BDF8", "#FB923C", "#94A3B8", "#4ADE80"],
            **({"markers": True} if kind == "line" else {"barmode": "group"}))
        return fig
    d = df.assign(**{x: df[x].astype(str)}) if x in cats else chart_frame(df, kind, x)
    # Aggregates are already small. Only trim silly cases: >50 bars keep the
    # top 50, >500 line points get thinned evenly. Full result stays in table.
    note = ""
    if kind == "bar" and len(d) > 50:
        d, note = d.nlargest(50, y), " (top 50 shown)"
    if kind == "line" and len(d) > 500:
        step = -(-len(d) // 500); d, note = d.iloc[::step], " (thinned for display)"
    make = px.line if kind == "line" else px.bar
    return make(d, x=x, y=y, title=f"{label(y)} by {label(x).lower()}{note}", color_discrete_sequence=[COLORS["trips"]],
                labels={c: label(c) for c in df.columns}, **({"markers": True} if kind == "line" else {}))
