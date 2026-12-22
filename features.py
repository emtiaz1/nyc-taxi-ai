"""Small helpers for the extra bits: fare estimate, peak hour, chart ZIP."""
import io, zipfile

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAYS_BN = ["সোম", "মঙ্গল", "বুধ", "বৃহঃ", "শুক্র", "শনি", "রবি"]

def fare_estimate(distance_mi, per_mile, base_fare=3.0, hour=None, passengers=1):
    """Rough fare guess using the average $/mile in the data.

    Returns dict(estimate, low, high, per_mile). Rush hours (7-9, 16-19 on
    weekdays is unknown here, so hour alone) add a 15% congestion uplift,
    matching the higher totals seen in peak data. Range is +/-20%.
    """
    if distance_mi <= 0:
        raise ValueError("distance must be positive")
    est = base_fare + per_mile * distance_mi
    if hour is not None and (7 <= hour <= 9 or 16 <= hour <= 19):
        est *= 1.15
    return {"estimate": round(est, 2), "low": round(est * 0.8, 2),
            "high": round(est * 1.2, 2), "per_mile": round(per_mile, 2)}

def peak_cell(heat):
    """Find the busiest weekday+hour combo."""
    if heat is None or len(heat) == 0:
        return None
    row = heat.loc[heat["trips"].idxmax()]
    return {"weekday": int(row["weekday"]), "hour": int(row["pickup_hour"]),
            "trips": int(row["trips"])}

def charts_zip(named_pngs):
    """Pack the chart PNGs into one ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in named_pngs.items():
            if data:
                z.writestr(name if name.endswith(".png") else name + ".png", data)
    return buf.getvalue()

def ab_compare(a, b):
    """A vs B numbers: means, % gap, Welch t, Cohen's d."""
    import math
    a = [float(x) for x in a if x is not None]; b = [float(x) for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("need at least 2 values in each group")
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    va = sum((x-ma)**2 for x in a)/(len(a)-1); vb = sum((x-mb)**2 for x in b)/(len(b)-1)
    se = math.sqrt(va/len(a) + vb/len(b)) or 1e-9
    pooled = math.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2)) or 1e-9
    return {"mean_a": round(ma, 3), "mean_b": round(mb, 3),
            "diff_pct": round(100*(ma-mb)/mb, 2) if mb else None,
            "welch_t": round((ma-mb)/se, 3), "cohens_d": round((ma-mb)/pooled, 3),
            "n_a": len(a), "n_b": len(b)}

# --- answer cache -------------------------------------------------------
# Same question again? No point paying the LLM twice. Standalone questions
# only though -- a follow-up like "show that by hour" depends on context.
import hashlib, json, re, time, unicodedata
from collections import OrderedDict

def normalize_question(q):
    """Lowercase, tidy spaces/punctuation, so near-identical asks match."""
    q = unicodedata.normalize("NFC", str(q)).strip().lower()
    q = re.sub(r"\s+", " ", q)
    return q.strip(" ?।.!")

def is_followup(q):
    q = normalize_question(q)
    if re.search(r"\b(that|those|it|same)\b", q): return True
    return any(w in q for w in ("ওটা", "সেটা", "ওইটা", "একই"))

def answer_cache_key(question, filters_text=""):
    """Key = normalized question + filters. Filter order should not matter."""
    try:
        f = json.loads(filters_text) if filters_text else {}
        f = {k: sorted(v) if isinstance(v, list) else v for k, v in sorted(f.items())}
        ftext = json.dumps(f, sort_keys=True, default=str)
    except Exception:
        ftext = re.sub(r"\s+", " ", str(filters_text)).strip().lower()
    raw = normalize_question(question) + "|" + ftext
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

class AnswerCache:
    """Tiny session cache, newest 20 answers. Errors never get cached."""
    def __init__(self, max_items=20):
        self.max_items, self.items, self.hits, self.misses = max_items, OrderedDict(), 0, 0
    def get(self, key):
        hit = self.items.get(key)
        if hit is None:
            self.misses += 1; return None
        self.hits += 1; self.items.move_to_end(key)
        out = dict(hit)
        if out.get("df") is not None: out["df"] = out["df"].copy()
        out["cached"] = True
        out["original_seconds"] = hit.get("seconds", 0)
        out["seconds"] = 0
        return out
    def put(self, key, answer):
        if not answer or answer.get("error") or answer.get("df") is None:
            return False
        saved = dict(answer); saved["df"] = answer["df"].copy()
        saved["cached"] = False; saved["cached_at"] = time.strftime("%H:%M:%S")
        self.items[key] = saved; self.items.move_to_end(key)
        while len(self.items) > self.max_items: self.items.popitem(last=False)
        return True
    def clear(self):
        self.items.clear(); self.hits = self.misses = 0

def chart_sample(df, max_points=5000, seed=42):
    """Display sample for heavy charts. KPIs/SQL still use every row --
    this only stops the browser drawing 100k dots nobody can tell apart."""
    if df is None or len(df) <= max_points: return df
    return df.sample(n=max_points, random_state=seed).sort_index()

# --- what-if + zone picks -------------------------------------------------
def whatif_simulator(trips, revenue, fare_change_pct, elasticity=-0.3):
    """Fare up/down, what happens to trips and revenue?

    Simple elasticity model: % change in trips = elasticity x % fare change.
    Elasticity is negative (dearer fare, fewer trips); -0.3 is a common
    rough guess for taxis, the slider lets sir try other values. Revenue
    per trip scales with the fare, tips and tolls are ignored, so treat
    this as a ballpark, not a forecast.
    """
    if trips <= 0 or revenue < 0:
        raise ValueError("need some trips first")
    if not -90 <= fare_change_pct <= 200:
        raise ValueError("fare change out of range")
    demand_pct = elasticity * fare_change_pct
    new_trips = max(0.0, trips * (1 + demand_pct / 100))
    per_trip = revenue / trips
    new_revenue = new_trips * per_trip * (1 + fare_change_pct / 100)
    return {"trips_now": int(trips), "revenue_now": round(float(revenue), 2),
            "trips_new": int(round(new_trips)), "revenue_new": round(new_revenue, 2),
            "trips_change_pct": round(demand_pct, 2),
            "revenue_change_pct": round(100 * (new_revenue - revenue) / revenue, 2) if revenue else None,
            "avg_revenue_per_trip": round(per_trip, 2)}

def zone_recommendations(zones, top_n=5, lang="en"):
    """Rank pickup zones: money per active hour first, demand second.

    zones needs pickup_zone, pickup_borough, trips, revenue, active_hours.
    Score mixes revenue/hour (60%) and trip volume (40%), each scaled
    0-1 across the zones given, so a busy-but-cheap zone does not win
    just on volume. Tiny zones are dropped, their numbers jump around.
    """
    import math
    df = zones.copy()
    if len(df) == 0:
        return df
    df = df[df["trips"] >= 50]
    if len(df) == 0:
        return df
    df["revenue_per_hour"] = df["revenue"] / df["active_hours"].clip(lower=1)
    df["avg_total"] = df["revenue"] / df["trips"]
    def scale(s):
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo) if hi > lo else s * 0 + 0.5
    df["score"] = (0.6 * scale(df["revenue_per_hour"])
                   + 0.4 * scale(df["trips"].apply(math.log1p))).round(3)
    df = df.sort_values(["score", "revenue_per_hour"], ascending=False).head(top_n).reset_index(drop=True)
    med_rph = zones["revenue"].sum() / max(1, zones["active_hours"].sum())
    reasons = []
    for _, r in df.iterrows():
        bits = []
        if r["revenue_per_hour"] > 1.5 * med_rph:
            bits.append("high revenue per hour" if lang == "en" else "ঘণ্টায় আয় বেশি")
        if r["trips"] >= df["trips"].median():
            bits.append("steady demand" if lang == "en" else "চাহিদা স্থির")
        if r["avg_total"] >= df["avg_total"].median():
            bits.append("good fare per trip" if lang == "en" else "ট্রিপপ্রতি ভাড়া ভালো")
        reasons.append(", ".join(bits) or ("balanced pick" if lang == "en" else "সবদিকে মোটামুটি ভালো"))
    df["reason"] = reasons
    df["rank"] = range(1, len(df) + 1)
    return df[["rank", "pickup_zone", "pickup_borough", "trips", "revenue",
               "revenue_per_hour", "avg_total", "score", "reason"]]
