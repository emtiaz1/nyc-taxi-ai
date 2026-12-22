"""Six required chart types (Plotly) plus rule-based chart choice for AI answers."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
pio.templates.default = "plotly_dark"

COLORS = {"trips": "#14B8A6", "fare": "#FACC15", "revenue": "#38BDF8", "duration": "#A78BFA"}
TEMPLATE = "plotly_dark"
SCALE = [[0, "#0B1220"], [0.5, "#0F766E"], [1, "#FACC15"]]   # heatmap / map colours

def set_theme(name):
    """Switch every chart between dark navy and light. Call before building figures."""
    global TEMPLATE, SCALE
    if name == "light":
        TEMPLATE = "plotly_white"
        SCALE = [[0, "#E0F2F1"], [0.5, "#14B8A6"], [1, "#B45309"]]
        COLORS.update(fare="#D97706", revenue="#0284C7", duration="#7C3AED")
    else:
        TEMPLATE = "plotly_dark"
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
    """Readable name for a column; unknown names are tidied, so AI results also read well."""
    return LABELS.get(col, str(col).replace("_", " ").capitalize())

def dual_axis_line(df):
    """1) Trips (bars/line, left) and average fare (line, right) per day."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["pickup_date"], y=df["trips"], name="Trips", line=dict(color=COLORS["trips"])))
    fig.add_trace(go.Scatter(x=df["pickup_date"], y=df["avg_fare"], name="Avg fare (USD)",
                             yaxis="y2", line=dict(color=COLORS["fare"])))
    fig.update_layout(title="Trips and average fare per day", xaxis_title="Date",
        yaxis=dict(title="Trips"), yaxis2=dict(title="Avg fare (USD)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    return fig

def zone_map(df, geojson, metric="trips"):
    """2) Choropleth of all pickup zones. df: zone_id, pickup_zone and the metric."""
    fig = px.choropleth_map(df, geojson=geojson, locations="zone_id", color=metric, hover_name="pickup_zone",
        color_continuous_scale=SCALE, map_style="white-bg", zoom=9, center={"lat": 40.70, "lon": -73.94},
        opacity=0.9, title=f"{label(metric)} by pickup zone", labels={metric: label(metric)})
    fig.update_layout(height=600, margin=dict(l=0, r=0, b=0))
    return fig

def zone_chart(df, metric="trips"):
    """Ranked zone bars, shown beside the map (and alone if the zone shapes cannot be downloaded)."""
    d = df.sort_values(metric).tail(20)
    fig = px.bar(d, x=metric, y="pickup_zone", orientation="h", color_discrete_sequence=[COLORS["trips"]],
                 title=f"{label(metric)}: 20 busiest pickup zones")
    fig.update_layout(yaxis_title="Pickup zone", xaxis_title=label(metric), height=560); fig.update_yaxes(dtick=1)
    return fig

def heatmap(df):
    """3) Weekday x hour trip heatmap. df: weekday, pickup_hour, trips."""
    piv = df.pivot(index="weekday", columns="pickup_hour", values="trips").fillna(0)
    piv.index = [DAYS[int(i)] for i in piv.index]
    fig = px.imshow(piv, labels=dict(x="Hour of day", y="Weekday", color="Trips"),
                    title="Trips by weekday and hour", color_continuous_scale=SCALE, aspect="auto")
    return fig

def box_plot(df, by="pickup_borough"):
    """4) Fare distribution box plot from a sampled trip-level frame."""
    fig = px.box(df, x=by, y="fare_amount", points=False, title=f"Fare by {label(by).lower()}", labels=LABELS,
                 color_discrete_sequence=[COLORS["fare"]])
    fig.update_yaxes(range=[0, 80]); return fig

def sankey(df):
    """5) Borough-to-borough flow Sankey. df: pickup_borough, dropoff_borough, trips."""
    # Pickups on the left and drop-offs on the right, so trips inside one borough do not loop back.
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
    """6) Stacked bar with drill-down (caller switches x from boroughs to the zones of one borough)."""
    order = df.groupby(x)[y].sum().sort_values(ascending=False).index.tolist()
    fig = px.bar(df, x=x, y=y, color=color, title=f"Trips by payment type, {place}", barmode="stack", labels=LABELS,
                 category_orders={x: order}, color_discrete_map=PAY_COLORS)
    return fig

def anomaly_scatter(df):
    """Distance against fare with the flagged trips highlighted. df has a boolean 'flagged' column."""
    d = df.assign(status=df["flagged"].map({True: "Unusual", False: "Typical"})).sort_values("flagged")
    return px.scatter(d, x="trip_distance", y="fare_amount", color="status", hover_data=["pickup_zone", "dropoff_zone", "duration_min"],
        color_discrete_map={"Unusual": COLORS["fare"], "Typical": "#94a3b8"}, title="Unusual trips: distance against fare",
        labels={"trip_distance": "Distance (miles)", "fare_amount": "Fare (USD)"})

TIME_COLS = ("pickup_date", "pickup_hour", "weekday", "hour", "day", "date", "month")

def _axes(df):
    """Split columns into (time, category, number). Hour and weekday are time axes, not measures."""
    time_c = [c for c in df.columns if c.lower() in TIME_COLS or pd.api.types.is_datetime64_any_dtype(df[c])]
    num = [c for c in df.columns if c not in time_c and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    return time_c, [c for c in df.columns if c not in time_c and c not in num], num

def choose_chart(df):
    """Plain rules: time+number=line, category+number=bar, two numbers=scatter, else table."""
    if df is None or len(df) < 1 or len(df.columns) < 2: return "table"
    time_c, cats, num = _axes(df)
    if len(cats) > 1 or not num: return "table"
    if time_c and not cats: return "line"
    if cats: return "bar"
    return "scatter" if len(num) >= 2 else "table"

def chart_columns(df, kind):
    """The (x, y) columns auto_chart uses, so exports draw the same chart. None when nothing fits."""
    time_c, cats, num = _axes(df)
    if kind == "scatter": return (num[0], num[1]) if len(num) >= 2 else None
    x = (time_c + cats + num)[0]
    y = [c for c in num if c != x]
    return (x, y[0]) if y else None

def auto_chart(df, kind=None):
    """Build the chart chosen by choose_chart (or a manual override). None means show the table only."""
    kind = kind or choose_chart(df)
    if kind == "table" or df is None or len(df) == 0: return None
    time_c, cats, num = _axes(df)
    if kind == "scatter" and len(num) >= 2:
        return px.scatter(df, x=num[0], y=num[1], hover_name=cats[0] if cats else None, title=f"{label(num[1])} vs {label(num[0]).lower()}",
                          color_discrete_sequence=[COLORS["trips"]], labels={c: label(c) for c in df.columns})
    x = (time_c + cats + num)[0]
    y = [c for c in num if c != x]
    if kind not in ("line", "bar") or not y: return None
    d = df.assign(**{x: df[x].astype(str)}) if x in cats else df
    if kind == "line": d = d.sort_values(x)
    make = px.line if kind == "line" else px.bar
    return make(d, x=x, y=y[0], title=f"{label(y[0])} by {label(x).lower()}", color_discrete_sequence=[COLORS["trips"]],
                labels={c: label(c) for c in df.columns}, **({"markers": True} if kind == "line" else {}))
