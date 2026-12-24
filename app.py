"""NYC Taxi AI Analytics Platform — CSE638 Deep Learning capstone (Streamlit entry point).

Team: Montakir Emtiaz Ahmed (262-25-017), Pulak Debnath (262-25-009), Golam Azam Chowdhury Taj (251-25-002)
Teacher: Sadat Hasan, Dept. of CSE, Daffodil International University.
Run: streamlit run app.py
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import plotly.express as px
import streamlit as st

from data_layer.core import ensure_data, connect, quality_report, schema_dict, filtered_aggregate, column_profile, outlier_check, cleaning_steps, zone_geojson
from llm.pipeline import ask, explain_trips, system_prompt, preset_insights, narrate, has_key, LLMError, Memory, PRESET_TASKS, PROVIDERS, model_name
import compare as cmp
import eda
from viz.charts import (dual_axis_line, zone_map, zone_map_dark, MAP_VIEWS, zone_chart, anomaly_scatter, heatmap, box_plot, sankey,
                        stacked_bar, choose_chart, chart_split, chart_columns, chart_frame, day_names, auto_chart, label, set_theme)
from reports.export import make_pdf, make_docx, make_xlsx, make_eval_pdf, result_chart, _chart_png, _plain
from features import (fare_estimate, fare_line_sql, per_day, short_number, peak_cell, charts_zip, whatif_simulator,
                      zone_recommendations, DAYS, DAYS_BN,
                      AnswerCache, answer_cache_key, is_followup)
from icons import icon, section

ROOT0 = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="NYC Taxi AI Analytics", layout="wide",
                   page_icon=os.path.join(ROOT0, "assets", "icon.png"))
# Theme: dark navy (default, readable for long demo) or light, teal primary,
# taxi-yellow accent. The sidebar button flips it; choice lives in session state.
THEMES = {
 "dark": dict(bg="#0B1220", bg2="#0E1830", card="#111C30", border="#1E3A4C", sidebar="#0D1626",
              text="#E5EDF7", muted="#9FB3C8", accent="#14B8A6", yellow="#FACC15", metric="#FACC15"),
 "light": dict(bg="#F6F8FB", bg2="#FFFFFF", card="#FFFFFF", border="#D8E2EC", sidebar="#EEF3F8",
               text="#0F2233", muted="#5B7186", accent="#0F766E", yellow="#FACC15", metric="#0F766E")}
if "theme" not in st.session_state: st.session_state.theme = "dark"
if st.sidebar.button(":material/light_mode: Light theme / হালকা থিম" if st.session_state.theme == "dark"
                     else ":material/dark_mode: Dark theme / গাঢ় থিম", key="theme_toggle"):
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
    st.rerun()
THEME = st.session_state.theme
C = THEMES[THEME]
PLOTLY_TEMPLATE = set_theme(THEME)   # Plotly template follows the UI theme
st.markdown(f"""<style>
:root{{--bg:{C['bg']};--bg2:{C['bg2']};--card:{C['card']};--border:{C['border']};
 --sidebar:{C['sidebar']};--text:{C['text']};--muted:{C['muted']};--accent:{C['accent']};
 --yellow:{C['yellow']};--metric:{C['metric']}}}
.stApp{{background:linear-gradient(180deg,var(--bg),var(--bg2));color:var(--text)}}
[data-testid="stMetric"]{{background:var(--card);border:1px solid var(--border);
 border-top:3px solid var(--yellow);border-radius:14px;padding:14px 16px}}
[data-testid="stMetricValue"]{{color:var(--metric)}}
[data-testid="stMetricLabel"],[data-testid="stCaptionContainer"]{{color:var(--muted)}}
/* Card names and changes wrap to a second line, never cut with "..." */
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *,[data-testid="stMetricDelta"],[data-testid="stMetricDelta"] *
{{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}}
[data-testid="stMetricValue"]{{font-size:clamp(1.3rem,2.3vw,2.25rem)}}
/* The help text opens from anywhere on the card, not only from the "?" */
[data-testid="stMetric"]{{position:relative}}
[data-testid="stMetric"] *:has([data-testid="stTooltipHoverTarget"]),[data-testid="stMetric"] [data-testid="stTooltipHoverTarget"]{{position:static!important}}
[data-testid="stMetric"] [data-testid="stTooltipHoverTarget"]::after{{content:"";position:absolute;inset:0}}
[data-testid="stMetricChart"]{{position:relative;z-index:1}}
section[data-testid="stSidebar"]{{background:var(--sidebar)}}
section[data-testid="stSidebar"] *{{color:var(--text)}}
.stTabs [data-baseweb="tab"]{{font-weight:600;color:var(--muted)}}
.stTabs [aria-selected="true"]{{color:var(--accent);border-bottom:3px solid var(--yellow)}}
h1,h2,h3{{color:var(--text)}} .hero{{font-size:1.05rem;color:var(--muted)}}
.stMarkdown,.stText,p,li,label{{color:var(--text)}}
/* Sentences are justified. Tables, buttons, tabs and card names are not. */
.stApp [data-testid="stMarkdownContainer"] :is(p,li),[data-testid="stCaptionContainer"] p{{text-align:justify}}
:is(button,label,summary,table,[data-testid="stMetric"],[role="tab"],[data-testid="stTooltipContent"]) :is(p,li){{text-align:inherit!important}}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{{background:var(--card);color:var(--text)}}
.sec-head{{display:flex;align-items:center;gap:.65rem;margin:1.1rem 0 .45rem}}
.sec-badge{{display:inline-flex;align-items:center;justify-content:center;width:38px;height:38px;flex:0 0 38px;
 border-radius:11px;color:var(--accent);background:var(--card);border:1px solid var(--border);
 box-shadow:inset 0 -3px 0 var(--yellow)}}
.sec-title{{margin:0!important;padding:0!important;line-height:1.25}}
.line-icon{{display:block}}
.hero-head{{display:flex;align-items:center;gap:.8rem}}
.hero-badge{{display:inline-flex;align-items:center;justify-content:center;width:52px;height:52px;flex:0 0 52px;
 border-radius:15px;color:#0B1220;background:var(--yellow);border:1px solid var(--border)}}
.side-head{{display:flex;align-items:center;gap:.55rem;color:var(--text);font-weight:700;margin:.4rem 0 .2rem}}
.side-head .line-icon{{color:var(--accent)}}
</style>""", unsafe_allow_html=True)
if THEME == "light":
    # Streamlit itself stays on its dark theme, so its own parts need light colors here.
    st.markdown("""<style>
.stApp{color-scheme:light}
[data-testid="stHeader"]{background:var(--bg)!important}
[data-testid="stHeader"] :is(button,span,p,svg,a){color:var(--text)!important}
:is([data-testid="stBaseButton-secondary"],[data-testid="stExpander"] details){background:var(--card)!important;color:var(--text)!important;border-color:var(--border)!important}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--accent)!important}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primary"] *{background-color:var(--accent)!important;color:#FFFFFF!important}
button:disabled{opacity:.55}
:is([data-testid="stMultiSelect"],[data-testid="stSelectbox"]) [role="group"],
:is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"]){background:var(--card)!important;border-color:var(--border)!important}
:is([data-testid="stMultiSelect"],[data-testid="stSelectbox"],[data-testid="stTextInput"],[data-testid="stNumberInput"]) :is(input,button,svg,span,div){color:var(--text)!important}
:is([data-testid="stTextInput"],[data-testid="stNumberInput"]) input{background:transparent!important}
:is([data-testid="stMultiSelect"],[data-testid="stSelectbox"],[data-testid="stTextInput"]) input::placeholder{color:var(--muted)!important;-webkit-text-fill-color:var(--muted);opacity:1}
/* Empty radio and check boxes: white with a gray edge */
[data-testid="stRadioOption"]:not(:has(input:checked))>div>div:first-child,[data-testid="stRadioOption"]:not(:has(input:checked))>div>div:first-child *,
[data-testid="stCheckbox"]:not(:has(input:checked)) label>div:first-of-type{background:var(--card)!important}
[data-testid="stRadioOption"]:not(:has(input:checked))>div>div:first-child{box-shadow:0 0 0 1px var(--muted);border-radius:50%}
[data-testid="stCheckbox"]:not(:has(input:checked)) label>div:first-of-type{box-shadow:0 0 0 1px var(--muted);border-radius:4px}
[data-testid="stMultiSelectTagsContainer"] [role="row"]{background:#CCEFEA!important}
[data-testid="portal"] [role="listbox"],[role="listbox"]{background:var(--card)!important}
[role="listbox"] *{color:var(--text)!important}
[role="option"]:is(:hover,[aria-selected="true"],[data-focused="true"]){background:#E0F2F1!important}
[data-testid="stTooltipContent"],[data-testid="stTooltipContent"] *{background:#0F2233!important;color:#FFFFFF!important}
[data-testid="stTooltipIcon"] *{color:var(--muted)!important;stroke:var(--muted)!important}
[data-testid="stAlertContainer"]{background:#E0F2FE!important;color:var(--text)!important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){background:#FEF3C7!important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){background:#DCFCE7!important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]){background:#FEE2E2!important}
[data-testid="stMetricDelta"]{background:#F1F5F9!important}
[data-testid="stMetricDelta"]:has([data-testid="stMetricDeltaIcon-Up"]){background:#DCFCE7!important}
[data-testid="stMetricDelta"]:has([data-testid="stMetricDeltaIcon-Down"]){background:#FEE2E2!important}
:is([data-testid="stMetricDelta"],[data-testid="stMetricDelta"] *){color:var(--text)!important}
.stMarkdown :not(pre)>code{background:#E8EEF4!important;color:#0F766E!important}
[data-testid="stTable"] *{color:var(--text)!important}
/* Tables, small card charts and SQL boxes are drawn dark; turning the colors around makes them light. */
[data-testid="stDataFrameResizable"],[data-testid="stMetricChart"],[data-testid="stCode"]{filter:invert(1) hue-rotate(180deg)}
</style>""", unsafe_allow_html=True)
try: st.logo(os.path.join(ROOT0, "assets", "logo.svg"))
except Exception: pass
TEAM = "Montakir Emtiaz Ahmed 262-25-017, Pulak Debnath 262-25-009, Golam Azam Chowdhury Taj 251-25-002"
META = ("Course: Deep Learning (CSE638) | Teacher: Sadat Hasan, Adj. Faculty, CSE, "
        "Daffodil International University | " + TEAM)

# Copy secrets to the environment once, so the background LLM thread can read them.
try:
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL", "GROQ_MODEL_2"):
        if st.secrets.get(name): os.environ.setdefault(name, st.secrets[name])
except Exception:
    pass   # no secrets file on a local run

ROOT = os.path.dirname(os.path.abspath(__file__))
SVG = {"toImageButtonOptions": {"format": "svg"}}   # camera icon on every chart saves SVG

def show(fig, key=None, **config):
    """Draw a chart with the shared settings and the active light/dark template."""
    fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color=C["text"])
    # Streamlit's chart theme always uses the dark text color, so the light theme skips it.
    st.plotly_chart(fig, width="stretch", config={**SVG, **config}, theme=None if THEME == "light" else "streamlit", key=key)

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
    if st.button(":material/auto_awesome: Explain with AI", key=f"b_{key}", disabled=not has_key(), help=None if has_key() else "Add an LLM key first"):
        try: st.session_state[f"t_{key}"] = (data_text, *with_clock("Writing explanation...", narrate, task, data_text, lang))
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

st.markdown(f'<div class="hero-head"><span class="hero-badge">{icon("taxi", 30)}</span>'
            '<h1 style="margin:0">NYC Taxi AI Analytics Platform</h1></div>', unsafe_allow_html=True)
st.caption(META)
if is_sample:
    st.warning("SAMPLE DATA: real TLC download failed, showing a labelled synthetic sample. "
               "Run scripts/build_data.py with internet to load real October 2026 data.")
else:
    st.success(f"Real TLC data: {quality['clean']:,} cleaned October 2026 yellow taxi trips "
               f"(from {quality['raw']:,} raw rows).")

# ---- language toggle ------------------------------------------------------
T = {
 "en": dict(filters="Filters", borough="Pickup borough", payment="Payment type", date="Pickup date",
   hour="Pickup hour", dist="Max distance (miles)", tabs=["Overview","Explore","AI Assistant","Predict","Anomalies"],
   trips="Trips", revenue="Revenue (USD)", duration="Avg duration (min)", fare="Avg fare (USD)", distance="Avg distance (mi)",
   ask="Ask", question="Question", zone_search="Zone search", fare_calc="Fare calculator",
   peak="Peak hour", whatif="What-if simulator", recommend="Recommended zones",
   fare_change="Fare change (%)", elasticity="Demand elasticity", download_zip="Download all charts (ZIP)", report_lang="Report language"),
 "bn": dict(filters="ফিল্টার", borough="পিকআপ বরো", payment="পেমেন্টের ধরন", date="পিকআপ তারিখ",
   hour="পিকআপ ঘণ্টা", dist="সর্বোচ্চ দূরত্ব (মাইল)", tabs=["সারসংক্ষেপ","অন্বেষণ","AI সহকারী","পূর্বাভাস","অস্বাভাবিক ট্রিপ"],
   trips="ট্রিপ", revenue="আয় (USD)", duration="গড় সময় (মিনিট)", fare="গড় ভাড়া (USD)", distance="গড় দূরত্ব (মাইল)",
   ask="জিজ্ঞেস করুন", question="প্রশ্ন", zone_search="জোন খুঁজুন", fare_calc="ভাড়া হিসাব",
   peak="ব্যস্ততম সময়", whatif="What-if হিসাব", recommend="সুপারিশ করা জোন",
   fare_change="ভাড়া বদল (%)", elasticity="চাহিদার elasticity", download_zip="সব chart ডাউনলোড (ZIP)", report_lang="রিপোর্টের ভাষা")}
lang = "bn" if st.sidebar.radio(":material/language: Language / ভাষা", ["English", "বাংলা"], horizontal=True) == "বাংলা" else "en"
L = T[lang]
st.sidebar.image(os.path.join(ROOT0, "assets", "logo.svg"), width=90)

# ---- shared filters -------------------------------------------------------
st.sidebar.markdown(f'<div class="side-head">{icon("filter", 20)}<span>{L["filters"]}</span></div>',
                    unsafe_allow_html=True)
boroughs = st.sidebar.multiselect(L["borough"],
    ["Manhattan","Queens","Brooklyn","Bronx","Staten Island","EWR"], default=[])
payments = st.sidebar.multiselect(L["payment"], ["Credit card","Cash"], default=[])
OCT = (pd.Timestamp("2026-10-01").date(), pd.Timestamp("2026-10-31").date())
dates = st.sidebar.slider(L["date"], *OCT, OCT, format="DD MMM")
hour_range = st.sidebar.slider(L["hour"], 0, 23, (0, 23))
max_dist = st.sidebar.slider(L["dist"], 1, 50, 50)
filters = {"pickup_borough": boroughs, "payment_label": payments,
           "date_range": dates, "hour_range": hour_range, "max_distance": max_dist}
where_bits, params = ["pickup_date BETWEEN ? AND ?", "pickup_hour BETWEEN ? AND ?", "trip_distance <= ?"], [str(dates[0]), str(dates[1]), hour_range[0], hour_range[1], max_dist]
if boroughs:
    where_bits.append(f"pickup_borough IN ({','.join('?'*len(boroughs))})"); params += boroughs
if payments:
    where_bits.append(f"payment_label IN ({','.join('?'*len(payments))})"); params += payments
WHERE = " AND ".join(where_bits)
@st.cache_data(show_spinner=False, max_entries=200)
def run_cached(sql, args, rows):
    """Streamlit reruns this file on every click. Same SQL, filters and data = saved result."""
    return base.cursor().execute(sql, list(args)).fetchdf()
def fq(sql):
    return run_cached(sql, tuple(params), quality["clean"])
@st.cache_data(show_spinner=False, max_entries=20)
def presets_cached(where, args, rows):
    return preset_insights(base, where, list(args))

kpis = fq(f"""SELECT count(*) trips, sum(total_amount) revenue, avg(duration_min) avg_duration_min,
    avg(fare_amount) avg_fare, avg(trip_distance) avg_distance FROM trips WHERE {WHERE}""").iloc[0].to_dict()
if not kpis["trips"]:
    st.warning("No trips match these filters. Widen them in the sidebar."); st.stop()
daily = fq(f"""SELECT pickup_date, count(*) trips, avg(fare_amount) avg_fare
    FROM trips WHERE {WHERE} GROUP BY 1 ORDER BY 1""")

_tab_icons = [":material/dashboard:", ":material/explore:", ":material/psychology:",
              ":material/trending_up:", ":material/warning:"]
tab_over, tab_explore, tab_ai, tab_pred, tab_anom = st.tabs(
    [f"{ic} {name}" for ic, name in zip(_tab_icons, L["tabs"])])

with tab_over:
    half = max(1, len(daily)//2)
    def delta(col):
        a, b = daily[col].iloc[:half].mean(), daily[col].iloc[half:].mean()
        return f"{100*(b-a)/a:+.1f}% " + ("vs first half" if lang == "en" else "প্রথম অর্ধেকের তুলনায়") if a else None
    c = st.columns(5)
    # Hover text: the full name, the exact number and what it means.
    tip = (dict(trips=f"Trips: {int(kpis['trips']):,} trips match the filters.", revenue=f"Revenue: USD {kpis['revenue']:,.0f}, everything passengers paid, tips and tolls included.",
                duration=f"Average duration: {kpis['avg_duration_min']:.2f} minutes from pickup to drop-off.", fare=f"Average fare: USD {kpis['avg_fare']:.2f} on the meter, without tips, tolls or fees.",
                distance=f"Average distance: {kpis['avg_distance']:.2f} miles per trip.") if lang == "en" else
           dict(trips=f"ট্রিপ: ফিল্টারে মোট {int(kpis['trips']):,}টি ট্রিপ।", revenue=f"আয়: USD {kpis['revenue']:,.0f}, tip ও toll সহ যাত্রীরা মোট যা দিয়েছেন।",
                duration=f"গড় সময়: pickup থেকে drop-off পর্যন্ত {kpis['avg_duration_min']:.2f} মিনিট।", fare=f"গড় ভাড়া: মিটারে USD {kpis['avg_fare']:.2f}, tip, toll ও ফি ছাড়া।",
                distance=f"গড় দূরত্ব: প্রতি ট্রিপে {kpis['avg_distance']:.2f} মাইল।"))
    change = " The change compares the second half of the chosen dates with the first half." if lang == "en" else " শতাংশটি বাছাই করা তারিখের শেষ অর্ধেকের সঙ্গে প্রথম অর্ধেকের তুলনা।"
    c[0].metric(":material/directions_car: " + L["trips"], short_number(kpis["trips"]), delta("trips"), chart_data=daily["trips"].tolist(), chart_type="area", help=tip["trips"] + change)
    c[1].metric(":material/payments: " + L["revenue"], short_number(kpis["revenue"]), help=tip["revenue"])
    c[2].metric(":material/schedule: " + L["duration"], f"{kpis['avg_duration_min']:.1f}", help=tip["duration"])
    c[3].metric(":material/receipt_long: " + L["fare"], f"{kpis['avg_fare']:.2f}", delta("avg_fare"), chart_data=daily["avg_fare"].tolist(), chart_type="line", help=tip["fare"] + change)
    c[4].metric(":material/route: " + L["distance"], f"{kpis['avg_distance']:.2f}", help=tip["distance"])
    st.caption("✓ Verified: KPIs and deltas computed live from DuckDB on the filtered trips." if lang=="en"
               else "✓ যাচাই করা: KPI ও delta ফিল্টার করা ট্রিপ থেকে DuckDB-তে live হিসাব করা।")
    section(st, "Data quality card", "quality")
    quality_names = {"raw": "Raw rows", "outside_oct": "Outside October", "bad_duration": "Duration not between 1 and 180 min",
        "negative_money": "Negative fare or total", "bad_distance": "Distance under 0.1 mile", "missing_passengers": "Missing passenger count (filled with 1)",
        "clean": "Rows after cleaning", "removed": "Rows removed", "duplicate_rows": "Exact duplicate rows",
        "iqr_outliers_fare_amount": "Fare outliers (IQR)", "iqr_outliers_trip_distance": "Distance outliers (IQR)",
        "iqr_outliers_duration_min": "Duration outliers (IQR)"}
    st.dataframe(pd.DataFrame([{"Check": quality_names.get(k, k), "Rows": f"{v:,}", "% of raw": f"{100*v/quality['raw']:.2f}"} for k, v in quality.items()]), height=460,
                 width="stretch", hide_index=True)
    st.caption("Cleaning: October 2026 only, duration 1-180 min, fare/total >= 0, distance at least 0.1 mile. "
               "Reasons can overlap. tip_amount covers card tips only. Duplicates and IQR outliers are reported, not removed.")
    with st.expander("Are the outliers errors or real trips?" if lang=="en" else "Outlier গুলো কি ভুল, নাকি আসল ট্রিপ?"):
        @st.cache_data(show_spinner=False)
        def outlier_rows(rows): return outlier_check(con)      # new count = new data
        st.dataframe(outlier_rows(quality["clean"]).rename(columns={"trip_group": "Group", "trips": "Trips", "airport_pct": "Airport trips %",
            "possible_speed_pct": "Speed 1 to 70 mph %", "median_miles": "Median miles", "median_minutes": "Median minutes",
            "revenue_pct": "Share of revenue %"}), width="stretch", hide_index=True)
        st.caption("All cleaned trips, sidebar filters not used. An error would show an impossible speed. A real long trip shows a normal speed and often starts or ends at an airport."
                   if lang=="en" else "পরিষ্কার করা সব ট্রিপ, sidebar এর ফিল্টার ছাড়া। ভুল হলে গতি অসম্ভব হতো। আসল লম্বা ট্রিপে গতি স্বাভাবিক থাকে, আর শুরু বা শেষ প্রায়ই airport এ হয়।")
    with st.expander("Missing values and statistics for every raw column"):
        st.dataframe(profile, width="stretch", hide_index=True)
    show(dual_axis_line(daily))
    all_zones = fq(f"""SELECT pu_zone_id AS zone_id, any_value(pickup_zone) AS pickup_zone, count(*) trips, avg(total_amount) avg_total,
        median(duration_min) median_duration FROM trips WHERE {WHERE} GROUP BY 1 ORDER BY trips DESC""")
    metric = st.selectbox("Map metric", ["trips", "avg_total", "median_duration"], format_func=label)
    if shapes:
        if THEME == "dark":
            view = st.radio("Map view" if lang == "en" else "Map এর এলাকা", list(MAP_VIEWS), horizontal=True)
            show(zone_map_dark(all_zones, shapes, metric, view), key=f"map_{view}", scrollZoom=False, displayModeBar=True)
            st.caption("White edge = the five highest zones. Brighter = higher. Hover over a zone for its numbers." + (" Each step on the color scale is 10 times more trips." if metric == "trips" else "")
                       if lang == "en" else "সাদা দাগ = সবচেয়ে ওপরের পাঁচটি zone। যত উজ্জ্বল, তত বেশি। Zone এর ওপর cursor নিলে সংখ্যা দেখাবে।" + (" রঙের প্রতি ধাপে ট্রিপ ১০ গুণ।" if metric == "trips" else ""))
        else: show(zone_map(all_zones, shapes, metric), scrollZoom=False, displayModeBar=True)      # the wheel scrolls the page
        st.caption("Zoom with the + and − buttons above the map. Drag to move it." if lang=="en" else "Map ছোট বড় করতে ওপরের + ও − বাটন চাপুন। সরাতে টেনে ধরুন।")
    else: st.info("Zone map needs the TLC zone shapes; they are not used with sample data or without internet.")
    show(zone_chart(all_zones.head(20), metric))

    # Where should a driver wait? Rank zones by money per active hour + demand.
    section(st, L["recommend"], "recommend")
    zone_stats = fq(f"""SELECT pickup_zone, pickup_borough, count(*) trips, sum(total_amount) revenue,
        count(DISTINCT date_trunc('hour', pickup_time)) active_hours
        FROM trips WHERE {WHERE} AND pickup_zone IS NOT NULL GROUP BY 1,2""")
    recs = zone_recommendations(zone_stats, top_n=5, lang=lang)
    if len(recs):
        show_rec = recs.copy()
        show_rec["revenue"] = show_rec["revenue"].round(0)
        show_rec["revenue_per_hour"] = show_rec["revenue_per_hour"].round(1)
        show_rec["avg_total"] = show_rec["avg_total"].round(2)
        st.dataframe(show_rec, width="stretch", hide_index=True)
        st.caption("Score = 60% revenue per active hour + 40% demand (log trips), from the filtered trips. "
                   "Zones under 50 trips are left out." if lang == "en" else
                   "Score = ৬০% সক্রিয় ঘণ্টায় আয় + ৪০% চাহিদা, ফিল্টার করা ট্রিপ থেকে। ৫০ ট্রিপের কম জোন বাদ।")

with tab_explore:
    # Compare, route and hourly map are worked out only while they are open.
    ex_find, ex_clean, ex_eda, ex_cmp, ex_route, ex_busy, ex_more = st.tabs(
        ["Key findings", "Data cleaning", "EDA", "Compare", "Route finder", "Hourly map", "Patterns and tools"] if lang == "en" else
        ["মূল তথ্য", "ডেটা পরিষ্কার", "EDA", "তুলনা", "Route খোঁজা", "ঘণ্টার map", "প্যাটার্ন ও টুল"], key=f"explore_{lang}", on_change="rerun")

@st.cache_data(show_spinner=False, max_entries=40)
def eda_run(what, where, args, rows, *extra):
    """Cached numbers for Explore: same filters, no second calculation."""
    return getattr(eda if hasattr(eda, what) else cmp, what)(base.cursor(), where, list(args), *extra)
eda_args = (WHERE, tuple(params), quality["clean"])

with ex_find:
    st.caption("Worked out from every trip that matches the filters. No AI." if lang == "en" else "ফিল্টারে মেলে এমন সব ট্রিপ থেকে হিসাব করা। AI ব্যবহার হয়নি।")
    found = eda_run("findings", *eda_args)
    for i in range(0, len(found), 2):
        for box, (title, value, en, bn) in zip(st.columns(2), found[i:i+2]):
            box.metric(eda.TITLES_BN[title] if lang == "bn" else title, value); box.caption(en if lang == "en" else bn)
    hours = eda_run("by_hour", *eda_args)
    show(eda.hour_chart(hours, "mph", "Average speed by hour", "Speed (mph)"))
    show(eda.hour_chart(hours, "tip_pct", "Card tips by hour", "Tip (% of fare)"))
    show(eda.hour_chart(hours, "per_mile", "Price per mile by hour", "USD per mile"))

with ex_clean:
    steps = cleaning_steps(con)
    st.caption("The rules run one after another on the raw file. The sidebar filters do not change this part." if lang == "en" else
               "নিয়মগুলো raw ফাইলের ওপর একটার পর একটা চলে। Sidebar এর ফিল্টারে এই অংশ বদলায় না।")
    show(eda.cleaning_chart(steps))
    why = {"Raw file": ("The TLC file as downloaded", "TLC থেকে নামানো ফাইল"),
           "Outside October": ("Pickup date is not in October 2026", "Pickup এর তারিখ অক্টোবর ২০২৬ এর না"),
           "Bad duration": ("Under 1 minute or over 180 minutes: usually a meter mistake, not a ride", "১ মিনিটের কম বা ১৮০ মিনিটের বেশি: সাধারণত মিটারের ভুল, আসল ট্রিপ না"),
           "Negative money": ("Looks like a refund or correction, not a ride", "দেখে refund বা সংশোধন মনে হয়, ট্রিপ না"),
           "Under 0.1 mile": ("The car hardly moved, so price per mile becomes absurd", "গাড়ি প্রায় নড়েনি, তাই প্রতি মাইলের ভাড়া অবাস্তব হয়ে যায়")}
    st.dataframe(pd.DataFrame({"Step": steps["step"], "Why": [why[s][lang == "bn"] for s in steps["step"]], "Rows removed": steps["removed"].map("{:,}".format),
                               "Rows left": steps["left"].map("{:,}".format)}), width="stretch", hide_index=True)
    st.markdown((f"- **Missing passenger count:** {quality['missing_passengers']:,} rows, filled with 1. The trip itself is fine, so it stays.\n"
                 f"- **Exact duplicates:** {quality['duplicate_rows']:,} found.\n- **Outliers:** kept. The check is under the Data quality card on the Overview tab.\n"
                 "- **New columns:** duration, speed, price per mile, weekday, hour, weekend, zone and borough names.") if lang == "en" else
                (f"- **যাত্রীসংখ্যা নেই:** {quality['missing_passengers']:,}টি সারি, ১ ধরা হয়েছে। ট্রিপ ঠিক আছে, তাই রাখা হয়েছে।\n"
                 f"- **হুবহু duplicate:** {quality['duplicate_rows']:,}টি।\n- **Outlier:** রাখা হয়েছে। কারণ Overview এর Data quality card এর নিচে আছে।\n"
                 "- **নতুন column:** সময়, গতি, প্রতি মাইলে ভাড়া, বার, ঘণ্টা, weekend, zone ও borough এর নাম।"))
    if (profile["missing_pct"].astype(float) > 0).any(): show(eda.missing_chart(profile))

with ex_eda:
    col = st.selectbox("Column" if lang == "en" else "কোন column", list(eda.MEASURES), format_func=lambda c: eda.name(c, lang))
    summary, hist, width = eda_run("distribution", *eda_args, col)
    show(eda.distribution_chart(summary, hist, width, col, lang))
    st.dataframe(pd.DataFrame([{"Trips": f"{int(summary['n']):,}", "Average": round(summary["mean"], 2), "Median": round(summary["median"], 2), "Std dev": round(summary["sd"], 2), "Min": round(summary["low"], 2),
        "25%": round(summary["q1"], 2), "75%": round(summary["q3"], 2), "99%": round(summary["p99"], 2), "Max": round(summary["high"], 2), "Skew": round(summary["skew"], 2)}]), width="stretch", hide_index=True)
    st.caption("The chart stops at the 99th percentile so the shape is visible. The table uses every trip." if lang == "en" else
               "আকৃতি বোঝার জন্য chart ৯৯তম percentile এ থামে। Table এ সব ট্রিপ ধরা আছে।")
    show(eda.correlation_chart(eda_run("correlation", *eda_args), lang))
    st.caption("1 = they rise together, 0 = no straight-line link, -1 = one rises when the other falls. Correlation does not prove a cause." if lang == "en" else
               "1 = একসাথে বাড়ে, 0 = সরল সম্পর্ক নেই, -1 = একটা বাড়লে অন্যটা কমে। Correlation মানেই কারণ না।")
    show(eda.fare_chart(eda_run("fare_points", *eda_args)))
    st.caption("Standard trips follow a line: more miles, more fare. JFK trips have a flat fare, so they form a level row." if lang == "en" else
               "Standard ট্রিপে দূরত্ব বাড়লে ভাড়া বাড়ে। JFK ট্রিপের ভাড়া নির্দিষ্ট, তাই সেগুলো সমান সারিতে থাকে।")

if ex_cmp.open:
    with ex_cmp:
        en = lang == "en"
        st.caption("Pick two groups. Every trip that matches the sidebar filters is used. The numbers are worked out without AI." if en else "দুটি দল বাছুন। Sidebar এর ফিল্টারে মেলে এমন সব ট্রিপ ধরা হয়। সংখ্যাগুলো AI ছাড়া হিসাব করা।")
        kind = st.selectbox("Compare by" if en else "কী দিয়ে তুলনা", list(cmp.KINDS), format_func=lambda k: cmp.KINDS[k][not en])
        left, right = st.columns(2)
        if kind == "dates":
            day = lambda n: pd.Timestamp(2026, 10, n).date()
            ga = left.date_input("Group A", (day(1), day(15)), min_value=OCT[0], max_value=OCT[1], key="cmp_da")
            gb = right.date_input("Group B", (day(16), day(31)), min_value=OCT[0], max_value=OCT[1], key="cmp_db")
            ready = len(ga) == 2 and len(gb) == 2
            if not ready: st.info("Pick a start and an end date for both groups." if en else "দুই দলেরই শুরু ও শেষের তারিখ বাছুন।")
            name_a, name_b = [f"{g[0]:%d %b} to {g[1]:%d %b}" if len(g) == 2 else "" for g in (ga, gb)]
        else:
            options = eda_run("choices", *eda_args, kind)
            ready = len(options) > 1
            if ready:
                ga = name_a = left.selectbox("Group A", options, index=0, key=f"cmp_a_{kind}")
                gb = name_b = right.selectbox("Group B", options, index=1, key=f"cmp_b_{kind}")
            else: st.info("The filters leave only one group. Widen them in the sidebar." if en else "ফিল্টারে শুধু একটি দল থাকে। Sidebar এ ফিল্টার বাড়ান।")
        if ready and ga == gb: st.info("Pick two different groups." if en else "দুটি আলাদা দল বাছুন।")
        elif ready:
            na, nb = eda_run("group_numbers", *eda_args, kind, ga), eda_run("group_numbers", *eda_args, kind, gb)
            if not (na["trips"] and nb["trips"]): st.info("One group has no trips with these filters." if en else "এই ফিল্টারে একটি দলে কোনো ট্রিপ নেই।")
            else:
                result = cmp.compare(na, nb)
                left.metric(name_a, f"{int(na['trips']):,} " + ("trips" if en else "ট্রিপ")); right.metric(name_b, f"{int(nb['trips']):,} " + ("trips" if en else "ট্রিপ"))
                st.markdown("**" + ("Biggest differences" if en else "সবচেয়ে বড় পার্থক্য") + "**\n" + "".join(f"\n- {x.replace('$', chr(92) + '$')}" for x in cmp.summary(result, name_a, name_b, lang)))
                show(cmp.difference_chart(result, name_a, name_b, lang))
                st.dataframe(pd.DataFrame({"Measure": [cmp.title(k, lang) for k in result["key"]], name_a: [cmp.shown(k, x) for k, x in zip(result["key"], result["a"])],
                    name_b: [cmp.shown(k, x) for k, x in zip(result["key"], result["b"])], "Difference": ["-" if pd.isna(x) else f"{x:+.1f}%" for x in result["diff"]]}), width="stretch", hide_index=True)
                explain_button("compare", cmp.AI_TASK, cmp.ai_table(result, name_a, name_b))
                show(cmp.share_chart(eda_run("hour_share", *eda_args, kind, ga), eda_run("hour_share", *eda_args, kind, gb), name_a, name_b))
                with st.expander("Statistics" if en else "পরিসংখ্যান"):
                    tests = result.dropna(subset=["d"])
                    st.dataframe(pd.DataFrame({"Measure": [cmp.title(k, lang) for k in tests["key"]], "Cohen's d": tests["d"].round(3), "Size": [cmp.size_word(d, lang) for d in tests["d"]],
                                               "Welch's t": tests["t"].round(1)}), width="stretch", hide_index=True)
                    st.caption("Cohen's d says how big a difference is next to the normal spread of trips. With this many trips Welch's t is large even for tiny differences, so trust d." if en else
                               "ট্রিপগুলোর স্বাভাবিক ওঠানামার তুলনায় পার্থক্য কত বড়, Cohen's d সেটা বলে। এত বেশি ট্রিপে ছোট পার্থক্যেও Welch's t বড় আসে, তাই d দেখুন।")

if ex_route.open:
    with ex_route:
        en = lang == "en"
        st.caption("Typical cost and time between two zones, from real trips that match the filters. No AI." if en else "দুই zone এর মধ্যে সাধারণত কত খরচ ও সময় লাগে, ফিল্টারে মেলে এমন আসল ট্রিপ থেকে। AI ব্যবহার হয়নি।")
        zones = eda_run("choices", *eda_args, "zone")
        if not zones: st.info("No zones match these filters." if en else "এই ফিল্টারে কোনো zone নেই।")
        else:
            left, right = st.columns(2)
            start = left.selectbox("From" if en else "কোথা থেকে", zones, index=zones.index("JFK Airport") if "JFK Airport" in zones else 0, key="route_from")
            places = eda_run("destinations", *eda_args, start, 300)
            ends = places["dropoff_zone"].tolist()
            if not ends: st.info("No drop-offs from this zone with these filters." if en else "এই ফিল্টারে এখান থেকে কোনো ট্রিপ নেই।")
            else:
                end = right.selectbox("To (most common first)" if en else "কোথায় (বেশি ট্রিপ আগে)", ends, key="route_to")
                r_, by_hour_ = eda_run("route", *eda_args, start, end)
                for box, (a, b) in zip(st.columns(4), ((("Trips", "ট্রিপ")[not en], f"{int(r_['trips']):,}"), (("Typical total", "সাধারণ খরচ")[not en], f"${r_['total']:.2f}"),
                                                       (("Typical time", "সাধারণ সময়")[not en], f"{r_['minutes']:.0f} min"), (("Distance", "দূরত্ব")[not en], f"{r_['miles']:.1f} mi"))): box.metric(a, b)
                if r_["trips"] < 30: st.warning("Fewer than 30 trips, so these numbers are only a rough guide." if en else "৩০টির কম ট্রিপ, তাই সংখ্যাগুলো শুধু ধারণা দেয়।")
                else: st.markdown(f"8 of 10 trips take between **{r_['low']:.0f} and {r_['high']:.0f} minutes**." if en else f"১০টির মধ্যে ৮টি ট্রিপে **{r_['low']:.0f} থেকে {r_['high']:.0f} মিনিট** লাগে।")
                if len(by_hour_) > 1:
                    quick, slow = by_hour_.loc[by_hour_["minutes"].idxmin()], by_hour_.loc[by_hour_["minutes"].idxmax()]
                    st.markdown(f"Fastest around **{int(quick['pickup_hour'])}:00** ({quick['minutes']:.0f} min), slowest around **{int(slow['pickup_hour'])}:00** ({slow['minutes']:.0f} min)." if en else
                                f"সবচেয়ে দ্রুত **{int(quick['pickup_hour'])}:00** টার দিকে ({quick['minutes']:.0f} মিনিট), সবচেয়ে ধীর **{int(slow['pickup_hour'])}:00** টার দিকে ({slow['minutes']:.0f} মিনিট)।")
                    show(cmp.route_chart(by_hour_, start, end))
                    st.caption(f"Green = fastest hour, red = slowest. Hours with fewer than {cmp.MIN_HOUR_TRIPS} trips are left out. Typical = median." if en else
                               f"সবুজ = সবচেয়ে দ্রুত ঘণ্টা, লাল = সবচেয়ে ধীর। {cmp.MIN_HOUR_TRIPS}টির কম ট্রিপের ঘণ্টা বাদ। সাধারণ = median।")
                st.markdown(f"**{'Where people go from' if en else 'এখান থেকে মানুষ কোথায় যায়:'} {start}**")
                st.dataframe(places.head(10).assign(minutes=lambda d: d["minutes"].round(1), total=lambda d: d["total"].round(2)).rename(columns={"dropoff_zone": "Drop-off zone", "trips": "Trips",
                    "minutes": "Median minutes", "total": "Median total (USD)"}), width="stretch", hide_index=True)

if ex_busy.open:
    with ex_busy:
        en = lang == "en"
        if not shapes: st.info("This map needs the TLC zone shapes, which are not used with sample data." if en else "এই map এ TLC zone এর আকৃতি লাগে, sample ডেটায় সেটা নেই।")
        else:
            st.caption("Press play, or drag the slider, to see which zones get busy in each hour. The average is per day, for the trips that match the filters. No AI." if en else
                       "কোন ঘণ্টায় কোন zone ব্যস্ত হয় দেখতে play চাপুন বা slider টানুন। ফিল্টারে মেলে এমন ট্রিপের দৈনিক গড়। AI ব্যবহার হয়নি।")
            grid, zone_names = eda_run("busy_zones", *eda_args)
            show(cmp.busy_map(grid, zone_names, shapes, THEME == "dark", 8), key=f"busy_{THEME}", scrollZoom=False, displayModeBar=True)
            st.caption("Each step on the color scale is 10 times more trips. The colors mean the same in every hour." if en else "রঙের প্রতি ধাপে ট্রিপ ১০ গুণ। সব ঘণ্টায় রঙের মানে একই।")

with ex_more:
    heat = per_day(fq(f"SELECT weekday, pickup_hour, count(*) trips FROM trips WHERE {WHERE} GROUP BY 1,2"), daily["pickup_date"])
    show(heatmap(heat))
    pk = peak_cell(heat)
    if pk:
        day = (DAYS_BN if lang == "bn" else DAYS)[pk["weekday"]]
        st.metric(":material/bar_chart: " + L["peak"], f"{day} {pk['hour']}:00", f"{pk['trips']:,} trips on an average {DAYS[pk['weekday']]}", delta_color="off")
    section(st, L["zone_search"], "zone")
    zq = st.text_input(L["zone_search"], "", key="zone_q", placeholder="e.g. JFK / Midtown")
    if zq:
        zrows = con.execute(f"""SELECT pickup_zone, pickup_borough, count(*) trips, avg(total_amount) avg_total,
            avg(duration_min) avg_duration, avg(trip_distance) avg_distance FROM trips
            WHERE {WHERE} AND lower(pickup_zone) LIKE ? GROUP BY 1,2 ORDER BY trips DESC LIMIT 10""",
            params + [f"%{zq.lower()}%"]).fetchdf()
        st.dataframe(zrows, width="stretch", hide_index=True)
        if len(zrows):
            zh = con.execute(f"""SELECT pickup_hour, count(*) trips FROM trips WHERE {WHERE}
                AND pickup_zone = ? GROUP BY 1 ORDER BY 1""", params + [zrows.iloc[0]["pickup_zone"]]).fetchdf()
            show(px.bar(zh, x="pickup_hour", y="trips", title=f"Trips by hour: {zrows.iloc[0]['pickup_zone']}",
                        color_discrete_sequence=["#14B8A6"]))
    if st.button(":material/archive: " + L["download_zip"]):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        def png_of(draw):
            fig, ax = plt.subplots(figsize=(8, 3.4)); draw(ax); fig.tight_layout()
            import io as _io; b = _io.BytesIO(); fig.savefig(b, format="png", dpi=180); plt.close(fig); return b.getvalue()
        piv = heat.pivot(index="weekday", columns="pickup_hour", values="trips").fillna(0)
        bundle = {"daily_trips_fare.png": _chart_png(daily).getvalue(),
                  "peak_heatmap.png": png_of(lambda ax: (ax.imshow(piv, aspect="auto", cmap="viridis"),
                      ax.set_xlabel("Hour"), ax.set_ylabel("Weekday"), ax.set_title("Average trips per day"))),
                  "top_zones.png": png_of(lambda ax: ax.barh(all_zones.head(15)["pickup_zone"][::-1],
                      all_zones.head(15)["trips"][::-1], color="#14B8A6"))}
        st.download_button(":material/download: " + L["download_zip"], charts_zip(bundle), "nyc_taxi_charts.zip", "application/zip")
    sample = fq(f"""SELECT pickup_borough, payment_label, fare_amount FROM trips
        WHERE {WHERE} ORDER BY hash(pickup_time) LIMIT 8000""")  # display sample only; KPIs above use every filtered trip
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
    section(st, f"Filtered aggregate by borough ({secs}s)", "table")
    st.dataframe(agg, width="stretch")

    # Fare goes up or down, then what? Elasticity is an assumption, not data.
    section(st, L["whatif"], "whatif")
    w1, w2 = st.columns(2)
    fare_pct = w1.slider(L["fare_change"], -50, 50, 10, key="wi_fare")
    elas = w2.slider(L["elasticity"], -1.0, 0.0, -0.3, 0.05, key="wi_elas",
                     help="How much demand reacts: -0.3 means a 10% fare rise cuts trips by about 3%.")
    wi = whatif_simulator(int(kpis["trips"]), float(kpis["revenue"]), fare_pct, elas)
    m1, m2, m3 = st.columns(3)
    m1.metric(L["trips"], f"{wi['trips_new']:,}", f"{wi['trips_change_pct']:+.1f}%")
    m2.metric(L["revenue"], f"${wi['revenue_new']:,.0f}", f"{wi['revenue_change_pct']:+.1f}%")
    m3.metric("Avg revenue / trip" if lang == "en" else "ট্রিপপ্রতি গড় আয়",
              f"${wi['avg_revenue_per_trip'] * (1 + fare_pct/100):.2f}")
    st.caption("Estimate only: trips change by elasticity x fare change, revenue per trip scales with fare. "
               "Tips and tolls ignored." if lang == "en" else
               "শুধু অনুমান: ট্রিপ বদল = elasticity x ভাড়া বদল। Tip আর toll ধরা হয়নি।")
    filtered_csv = fq(f"""SELECT pickup_time, pickup_borough, pickup_zone, dropoff_zone, trip_distance,
        duration_min, fare_amount, tip_amount, total_amount, payment_label FROM trips
        WHERE {WHERE} ORDER BY pickup_time LIMIT 10000""")
    st.download_button("Download filtered data CSV (10,000 rows)" if lang=="en" else "ফিল্টার করা ডেটা CSV ডাউনলোড (১০,০০০ row)",
                       lambda: filtered_csv.to_csv(index=False), "filtered_trips.csv", "text/csv", on_click="ignore")
    with st.expander("Browse single trips (first 500 of the filtered trips)" if lang=="en" else "একক ট্রিপ দেখুন (প্রথম ৫০০টি)"):
        st.dataframe(filtered_csv.head(500), width="stretch", hide_index=True)
    if st.button("Prepare Excel report" if lang=="en" else "Excel রিপোর্ট তৈরি করুন"):
        # Built on click only: 10,000 rows of Excel is slow.
        st.session_state.xlsx = (WHERE, tuple(params), make_xlsx({
            "By borough": agg, "By day": daily, "Top zones": all_zones, "Trips (max 10000)": filtered_csv}))
    if st.session_state.get("xlsx", ())[:2] == (WHERE, tuple(params)):
        st.download_button("Download Excel report", st.session_state.xlsx[2], "nyc_taxi_data.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tab_ai:
    st.write("Ask in plain language. Generated SQL is parsed and checked by the SQL guard before it runs. "
             "Gemini Flash-Lite answers first. Two Groq models are the backups. Without a Groq/Gemini key, "
             "a labelled rule-based demo answers a few fixed questions only.")
    if "memory" not in st.session_state: st.session_state.memory = Memory()
    if "answer_cache" not in st.session_state: st.session_state.answer_cache = AnswerCache()
    if st.button(":material/restart_alt: Reset conversation memory"):
        st.session_state.memory.reset(); st.session_state.answer_cache.clear()
        st.session_state.pop("answer", None); st.session_state.saved = []; st.success("Memory, saved answers and cache cleared.")
    memory_box = st.empty()
    question = st.text_input(L["question"] + " (English / বাংলা)", "কোন বরোতে সবচেয়ে লম্বা ট্রিপ হয়?" if lang=="bn" else "Which borough has the longest trips?")
    use_filters = st.checkbox("Apply the sidebar filters to my question", value=False)
    if st.button(":material/send: " + L["ask"], type="primary"):
        text = json.dumps({k: v for k, v in filters.items() if v}, default=str) if use_filters else ""
        # Same standalone question + same filters = cached answer, no LLM call.
        # Follow-ups skip the cache, they depend on the conversation.
        key = None if is_followup(question) else answer_cache_key(question, text)
        hit = st.session_state.answer_cache.get(key) if key else None
        if hit is not None:
            st.session_state.memory.add(question, hit["sql"], f"{len(hit['df'])} rows (cached)", hit["answer"])
            st.session_state.answer = hit
        else:
            # Saved in the session, so changing chart type/filter does not lose it.
            ans = with_clock("Generating SQL, checking it, running it...", ask, base, schema,
                             question, st.session_state.memory, text)
            if key: st.session_state.answer_cache.put(key, ans)
            st.session_state.answer = ans
            if not ans["error"]: st.session_state.saved = ([ans] + st.session_state.get("saved", []))[:10]
    turns = st.session_state.memory.turns
    memory_box.caption(f"Memory: {len(turns)} of 5 turns. " + (" > ".join(t["question"] for t in turns) if turns else "Ask a follow-up after your first question."))
    r = st.session_state.get("answer")
    ai = None
    if r:
        st.markdown(f"**Question:** {r['question']}")
        if r.get("cached"):
            st.success(("⚡ Cached answer" if lang == "en" else "⚡ Cache থেকে উত্তর") +
                       f" · saved {r.get('original_seconds', 0)}s · first asked {r.get('cached_at', '')}")
        st.caption(f"Answered by: {r['provider']} | {r['seconds']}s | retries: {r['retries']}")
        if r["sql"]: st.code(r["sql"], language="sql")
        (st.error if r["error"] else st.markdown)(r["answer"])
        if r["note"]: st.warning(r["note"])
        ai = {**r, "chart": None}
        if r["df"] is not None:
            kind = st.selectbox("Chart type (auto-chosen, override allowed)", ["auto", "line", "bar", "scatter", "table"])
            chosen = choose_chart(r["df"]) if kind == "auto" else kind
            hint = (r["question"], r.get("metric"))      # so the chart shows what was asked
            fig = auto_chart(r["df"], chosen, *hint)
            if fig is not None:
                show(fig)
                st.caption(r["caption"] or f"Chart type: {chosen}. The AI caption needs an LLM key.")
                x, y = chart_columns(r["df"], chosen, *hint)
                drawn = chart_frame(r["df"], chosen, x)
                split = chart_split(r["df"]); by = split[1] if split else None
                ai["chart"] = result_chart(drawn, x, y, chosen, by=by)
                c1, c2 = st.columns(2)
                c1.download_button("Download chart PNG", ai["chart"], "chart.png", "image/png")
                c2.download_button("Download chart SVG", result_chart(drawn, x, y, chosen, "svg", by), "chart.svg", "image/svg+xml")
            elif chosen != "table": st.info(f"This result does not fit a {chosen} chart.")
            elif kind == "auto" and len(r["df"]) == 1:   # one row: big numbers say more than a one-bar chart
                nums = [c for c in r["df"].select_dtypes("number") if c != "weekday"][:4]
                for box, c in zip(st.columns(max(1, len(nums))), nums): box.metric(label(c), f"{r['df'][c].iloc[0]:,.2f}".removesuffix(".00"))
            st.dataframe(day_names(r["df"]), width="stretch")
            d1, d2 = st.columns(2)
            d1.download_button("Download result CSV", r["df"].to_csv(index=False), "result.csv", "text/csv")
            d2.download_button("Download result Excel", make_xlsx({"Result": day_names(r["df"])}), "result.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if st.session_state.get("saved"):
        with st.expander(f"Saved answers ({len(st.session_state.saved)} of 10)" if lang=="en" else f"আগের উত্তর ({len(st.session_state.saved)}/10)"):
            for old in st.session_state.saved:
                st.markdown(f"**{old['question']}**"); st.markdown(old["answer"]); st.code(old["sql"] or "no SQL", language="sql")
    section(st, "Data story" if lang=="en" else "ডেটার গল্প", "story")
    story_data = json.dumps({"kpis": {k: float(v) for k, v in kpis.items()},
        "peak_hour_average_trips_per_day": {**peak_cell(heat), "weekday": DAYS[peak_cell(heat)["weekday"]]},
        "top_zones": fq(f"SELECT pickup_zone, count(*) trips FROM trips WHERE {WHERE} GROUP BY 1 ORDER BY 2 DESC LIMIT 5").to_dict("records")}, default=str)
    explain_button("story", "Write a short data story for a manager: headline, what happened, why it matters, "
                   "one action. Use only these verified numbers.", story_data)
    st.caption("✓ Verified numbers from DuckDB; the LLM only writes the story." if lang=="en"
               else "✓ সংখ্যাগুলো DuckDB থেকে যাচাই করা; LLM শুধু গল্পটা লেখে।")
    told = st.session_state.get("t_story")
    story = "\n".join(("• " if bullet else "") + text for bullet, text in _plain(told[1])) if told and told[0] == story_data else ""      # goes into the reports too
    section(st, "Preset insights", "idea")
    for name, df in presets_cached(WHERE, tuple(params), quality["clean"]).items():
        with st.expander(name):
            st.dataframe(df, width="stretch")
            explain_button(name, PRESET_TASKS[name], df.round(2).to_csv(index=False))
    section(st, "Export report", "export")
    st.caption("Includes the filters, key numbers, the data story and the AI answer, if you made them above." if lang == "en" else
               "ফিল্টার, মূল সংখ্যা, আর ওপরে বানানো থাকলে ডেটার গল্প ও AI এর উত্তর থাকবে।")
    narrative = (f"In October 2026 there were {int(kpis['trips']):,} cleaned trips in the current filter, "
                 f"revenue USD {kpis['revenue']:,.0f}, average duration {kpis['avg_duration_min']:.1f} minutes "
                 f"and average fare USD {kpis['avg_fare']:.2f}.")
    filter_text = (f"borough: {', '.join(boroughs) or 'all'}; payment: {', '.join(payments) or 'all'}; dates: {dates[0]:%d %b} to "
                   f"{dates[1]:%d %b %Y}; hours: {hour_range[0]} to {hour_range[1]}; distance up to {max_dist} miles")
    report_kpis = {"Trips": int(kpis["trips"]), "Revenue (USD)": kpis["revenue"], "Average duration (min)": kpis["avg_duration_min"],
                   "Average fare (USD)": kpis["avg_fare"], "Average distance (miles)": kpis["avg_distance"]}
    report_quality = {quality_names.get(k, k): v for k, v in quality.items()}
    meta = META + f" | Filters: {filter_text} | {'SAMPLE DATA' if is_sample else 'Real TLC October 2026 data'}"
    report_lang = st.radio(L["report_lang"], ["English", "বাংলা"], horizontal=True, key="report_lang")
    rlang = "bn" if report_lang == "বাংলা" else "en"
    if rlang == "bn":
        narrative = (f"২০২৬ সালের অক্টোবরে বর্তমান ফিল্টারে {int(kpis['trips']):,}টি পরিষ্কার ট্রিপ ছিল, "
                     f"আয় USD {kpis['revenue']:,.0f}, গড় সময় {kpis['avg_duration_min']:.1f} মিনিট "
                     f"এবং গড় ভাড়া USD {kpis['avg_fare']:.2f}।")
    # Each file is built when its button is clicked: one click, and ordinary use stays fast.
    report = (meta, report_kpis, report_quality, daily, narrative + ("\n" + story if story else ""), ai)
    c1, c2 = st.columns(2)
    c1.download_button("Download PDF report", lambda: make_pdf(*report, lang=rlang), "nyc_taxi_report.pdf", "application/pdf", on_click="ignore")
    c2.download_button("Download Word report", lambda: make_docx(*report, lang=rlang), "nyc_taxi_report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", on_click="ignore")

    # Hidden unless the address ends in ?eval=1, so visitors do not use up the LLM quota by accident.
    if st.query_params.get("eval") == "1":
        section(st, "Evaluation", "model")
        st.caption("10 benchmark questions and 20 phrasings, about 40 AI requests. If it stops, press the button again: it goes on from the last answer. Model errors, query speed and data quality are measured without AI. "
                   "Takes about 6 to 12 minutes. The PDF is for reading and the report.")
        tested = st.selectbox("Model to test (one per run)", PROVIDERS)
        @st.cache_resource
        def eval_answers():
            """Answers so far for each model. Kept on the server, so a lost connection does not lose them."""
            return {}
        slot = (tested, system_prompt(schema))      # new prompt = new test, old answers are not mixed in
        kept = eval_answers().setdefault(slot, {"questions": {}, "phrasings": {}, "done": None})
        if kept["questions"] and not kept["done"]: st.info(f"{len(kept['questions'])} of 10 questions and {len(kept['phrasings'])} of 20 phrasings are already answered by {tested}.")
        if kept["done"] and st.button("Clear and start again"): eval_answers().pop(slot); st.rerun()
        if st.button("Run evaluation", disabled=not has_key() or bool(kept["done"])):
            from benchmark.run import run as run_benchmark, run_phrasings, RateLimited
            from ml.models import pair_median_distances, train_all, anomalies
            from scripts.run_experiments import storage_numbers, results_zip
            note = st.empty()
            try:
                b = run_benchmark(base.cursor(), pause=8, progress=lambda m: note.info(m), only=tested, saved=kept["questions"])
                p = run_phrasings(base.cursor(), pause=5, progress=lambda m: note.info(m), only=tested, saved=kept["phrasings"]) or []
                note.info("Measuring speed and training the models, no AI used here...")
                times = pd.Series([filtered_aggregate(con, {"hour_range": (7, 9)}, "pickup_borough")[1] for _ in range(20)])
                metrics, fitted = train_all(base.cursor(), pair_median_distances(base.cursor()))
                full = {"is_sample": is_sample, "quality": quality,
                        "query_seconds": {"median": times.median(), "p95": times.quantile(.95), "runs": 20},
                        "storage": storage_numbers(base.cursor(), ensure_data()[0]),
                        "prediction": {"metrics": metrics, "importance": fitted["importance"], "n_train": fitted["n_train"],
                                       "n_test": fitted["n_test"], "split": "train Oct 1-20, test Oct 26-31 (time split, one seed)"},
                        "anomaly": anomalies(base.cursor())[3], "benchmark": b, "phrasings": p}
                text = lambda x: json.dumps(x, indent=1, default=str, ensure_ascii=False)
                kept["done"] = (b, p, make_eval_pdf(full, model_name(tested), TEAM), results_zip({"results.json": text(full), "benchmark/results/results.json": text(b), "benchmark/results/phrasings.json": text(p),
                    "quality.json": text({**quality, "is_sample": is_sample}), "schema.json": text(schema)}))
                note.empty(); st.rerun()
            except RateLimited as e: note.error(str(e))
        if kept["done"]:
            b, p, report, packed = kept["done"]
            new = [x for x in p if x.get("new")]
            st.write(f"{b['tested_provider']}: {sum(x['correct'] for x in b['results'])}/{b['n']} questions correct, {sum(x['ok'] for x in p)}/{len(p)} phrasings used the right columns ({sum(x['ok'] for x in new)}/{len(new)} on the new ones). "
                     + ("Every answer came from the AI model." if b["llm_benchmark"] else "NOT a valid benchmark: some answers did not come from an AI model."))
            st.dataframe(pd.DataFrame(b["results"])[["id", "type", "question", "correct", "provider", "retries", "seconds", "format_ok", "sql"]], width="stretch", hide_index=True)
            st.dataframe(pd.DataFrame(p)[["question", "must_use", "ok", "missing", "sql"]], width="stretch", hide_index=True)
            st.download_button("Download results (PDF)", report, "evaluation_results.pdf", "application/pdf", type="primary")
            with st.expander("Files for the code repository (team only)"):
                st.caption("The Predict tab reads these. Users do not need them.")
                st.download_button("Download code files (ZIP)", packed, "evaluation_files.zip", "application/zip")

with tab_pred:
    st.write("Trip-time prediction from pickup-known inputs only. Meter distance, fare and drop-off time "
             "are excluded because they leak the answer. Time split: train Oct 1-20, test Oct 26-31.")
    if os.path.exists(os.path.join(ROOT, "results.json")):
        res = json.load(open(os.path.join(ROOT, "results.json")))
        section(st, "Model comparison (real run, saved in results.json)", "model")
        if res["quality"].get("clean") != quality["clean"]:
            st.warning("These saved numbers come from an earlier version of the cleaned data. Run the evaluation again to refresh them.")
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
    section(st, L["fare_calc"], "fare")
    fc1, fc2 = st.columns(2)
    fc_dist = fc1.number_input("Distance (miles)", 0.1, 60.0, 5.0, 0.1)
    fc_hour = fc2.slider("Hour", 0, 23, 17, key="fc_hour")
    line = con.execute(fare_line_sql(WHERE), params + [fc_hour, fc_hour]).fetchdf().iloc[0]
    if line["n"] < 100:     # too few trips at this hour, use the whole day
        line = con.execute(fare_line_sql(WHERE), params + [0, 23]).fetchdf().iloc[0]
    if line["n"] >= 100 and line["per_mile"] > 0:
        est = fare_estimate(fc_dist, float(line["per_mile"]), float(line["base"]), float(line["error"]))
        st.metric(":material/payments: " + L["fare_calc"], f"${est['estimate']:.2f}",
                  f"usually ${est['low']:.2f} - ${est['high']:.2f}", delta_color="off")
        st.caption(f"${est['base']:.2f} base + ${est['per_mile']:.2f} per mile, fitted to {int(line['n']):,} standard-rate trips. "
                   "Meter fare only: no tip, tolls or surcharges. JFK trips are flat-rate and not covered.")
    else: st.info("Too few standard-rate trips in this filter to estimate a fare.")
    if st.button(":material/trending_up: Predict trip time", type="primary"):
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
    if st.button(":material/radar: Run anomaly detection", type="primary"): st.session_state.anom_on = True
    if st.session_state.get("anom_on"):
        try: flagged, plot, typical, inj = anom(WHERE, tuple(params))
        except ValueError as e: st.info(f"Not enough data: {e}."); st.stop()
        st.metric("Synthetic injection test", f"{inj['detected_in_top_1pct']}/100 fake odd trips in top 1%")
        show(anomaly_scatter(plot))
        st.dataframe(flagged, width="stretch")
        rows = flagged.reset_index(drop=True)
        if st.button((f":material/auto_awesome: Explain all {len(rows)} trips (1 AI request)" if lang == "en" else f":material/auto_awesome: সব {len(rows)}টি ট্রিপ ব্যাখ্যা করো (১টি AI request)"), disabled=not has_key()):
            facts = rows.drop(columns=["anomaly_score", "pickup_time"]).round(2); facts.index = facts.index + 1
            try: st.session_state.anom_all = ((WHERE, tuple(params), lang), *with_clock("Writing explanations...", explain_trips, facts, typical, lang))
            except (LLMError, ValueError) as e: st.error(f"LLM failed: {e}")
        told_all = st.session_state.get("anom_all")
        if told_all and told_all[0] == (WHERE, tuple(params), lang):
            st.table(pd.DataFrame({"No.": rows.index + 1, "Trip": rows["pickup_zone"].fillna("Unknown") + " to " + rows["dropoff_zone"].fillna("Unknown"), "Miles": rows["trip_distance"].map("{:.1f}".format),
                "Minutes": rows["duration_min"].map("{:.0f}".format), "Fare (USD)": rows["fare_amount"].map("{:.2f}".format), "Why it is unusual": [told_all[1].get(i + 1, "No explanation returned") for i in rows.index]}).set_index("No."))
            st.caption(f"Written by {told_all[2]} from the numbers in the table above.")
        pick = st.selectbox("Trip to explain", range(len(rows)), format_func=lambda i:
            f"{i+1}. {rows.pickup_zone[i]} to {rows.dropoff_zone[i]}: {rows.trip_distance[i]:.1f} mi, {rows.duration_min[i]:.0f} min, ${rows.fare_amount[i]:.0f}")
        trip = rows.loc[pick].drop("anomaly_score").to_dict()
        explain_button(f"anom{pick}", "Explain in business terms why this one trip is unusual compared with typical values, "
                       "and what a manager could check.", json.dumps({"trip": trip, "typical_median": typical}, default=str))
