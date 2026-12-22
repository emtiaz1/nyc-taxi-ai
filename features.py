"""Extra v4 helpers: fare calculator, peak-hour summary, chart ZIP bundle."""
import io, zipfile

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAYS_BN = ["সোম", "মঙ্গল", "বুধ", "বৃহঃ", "শুক্র", "শনি", "রবি"]

def fare_estimate(distance_mi, per_mile, base_fare=3.0, hour=None, passengers=1):
    """Estimate fare from the data's average fare per mile.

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
    """Busiest (weekday, hour) cell from a weekday/pickup_hour/trips frame."""
    if heat is None or len(heat) == 0:
        return None
    row = heat.loc[heat["trips"].idxmax()]
    return {"weekday": int(row["weekday"]), "hour": int(row["pickup_hour"]),
            "trips": int(row["trips"])}

def charts_zip(named_pngs):
    """Bundle {filename: png_bytes} into one ZIP download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in named_pngs.items():
            if data:
                z.writestr(name if name.endswith(".png") else name + ".png", data)
    return buf.getvalue()

def ab_compare(a, b):
    """Compare two numeric samples: means, % difference, Welch t, Cohen's d."""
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
