"""Task D: trip-time prediction (no leakage) + Isolation Forest anomaly detection."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["pu_zone_id","do_zone_id","pickup_hour","weekday","passenger_count",
            "pair_median_distance","pu_target","do_target","is_weekend","hour_sin","hour_cos"]

def fetch(con, where, limit):
    """Sample trip rows for one time period."""
    return con.execute(f"""SELECT pickup_date, pu_zone_id, do_zone_id, pickup_hour, weekday,
        passenger_count, duration_min FROM trips WHERE {where}
        ORDER BY hash(pickup_time, pu_zone_id, do_zone_id) LIMIT {int(limit)}""").fetchdf()

def _add_features(train, *frames):
    """Target encodings + pair median distance computed from TRAIN only (no test leakage)."""
    pu_t = train.groupby("pu_zone_id")["duration_min"].mean()
    do_t = train.groupby("do_zone_id")["duration_min"].mean()
    g = train["duration_min"].mean()
    out = []
    for df in frames:
        d = df.copy()
        d["pu_target"] = d["pu_zone_id"].map(pu_t).fillna(g)
        d["do_target"] = d["do_zone_id"].map(do_t).fillna(g)
        d["is_weekend"] = (d["weekday"] >= 5).astype(int)
        d["hour_sin"] = np.sin(2*np.pi*d["pickup_hour"]/24); d["hour_cos"] = np.cos(2*np.pi*d["pickup_hour"]/24)
        out.append(d)
    return out, pu_t, do_t, g

def train_all(con, pair_dist, n_train=150000, n_test=60000, seed=42):
    """Time split Oct 1-20 train / 21-25 validation(not tuned) / 26-31 test. Returns (metrics, bundle)."""
    train = fetch(con, "pickup_date <= DATE '2026-10-20'", n_train)
    test = fetch(con, "pickup_date >= DATE '2026-10-26'", n_test)
    for d in (train, test):
        d["pair_median_distance"] = [pair_dist.get((a,b), pair_dist.get("global", 2.5))
                                     for a,b in zip(d["pu_zone_id"], d["do_zone_id"])]
    (train, test), pu_t, do_t, g = _add_features(train, train, test)
    Xtr, ytr = train[FEATURES], np.log1p(train["duration_min"])
    Xte, yte = test[FEATURES], test["duration_min"].values
    models = {
        "Median (zone pair + hour)": None,
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=50, random_state=seed),
        "MLP (128, 64)": make_pipeline(StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128,64), alpha=0.001, max_iter=80,
                         early_stopping=True, random_state=seed)),
    }
    # Median baseline lookup from train
    med = train.groupby(["pu_zone_id","do_zone_id","pickup_hour"])["duration_min"].median()
    med_pair = train.groupby(["pu_zone_id","do_zone_id"])["duration_min"].median()
    preds = {}
    preds["Median (zone pair + hour)"] = np.array([
        med.get((a,b,h), med_pair.get((a,b), g))
        for a,b,h in zip(test["pu_zone_id"], test["do_zone_id"], test["pickup_hour"])])
    fitted = {}
    for name, model in models.items():
        if model is None: continue
        model.fit(Xtr, ytr); fitted[name] = model
        preds[name] = np.expm1(model.predict(Xte))
    metrics = {}
    for name, p in preds.items():
        p = np.clip(p, 1, 180)
        metrics[name] = {"MAE_min": round(float(mean_absolute_error(yte, p)),3),
                         "RMSE_min": round(float(np.sqrt(mean_squared_error(yte, p))),3),
                         "R2": round(float(r2_score(yte, p)),4)}
    # Permutation importance for the MLP on a test sample
    imp = permutation_importance(fitted["MLP (128, 64)"], Xte.head(5000), np.log1p(yte[:5000]),
                                 n_repeats=3, random_state=seed)
    importance = {f: round(float(v),4) for f, v in sorted(zip(FEATURES, imp.importances_mean),
                  key=lambda x: -x[1])}
    bundle = {"models": fitted, "pu_target": pu_t, "do_target": do_t, "global_mean": g,
              "pair_dist": pair_dist, "importance": importance,
              "n_train": len(train), "n_test": len(test)}
    return metrics, bundle

def pair_median_distances(con):
    """Historical median meter distance per zone pair (known before pickup as an estimate)."""
    df = con.execute("""SELECT pu_zone_id, do_zone_id, median(trip_distance) d, count(*) n
        FROM trips WHERE pickup_date <= DATE '2026-10-20'
        GROUP BY 1,2 HAVING count(*) >= 20""").fetchdf()
    out = {(int(a),int(b)): float(d) for a,b,d in zip(df.pu_zone_id, df.do_zone_id, df.d)}
    out["global"] = float(con.execute("SELECT median(trip_distance) FROM trips WHERE pickup_date <= DATE '2026-10-20'").fetchone()[0])
    return out

def predict(bundle, pu, do, hour, weekday, passengers, model_name="MLP (128, 64)"):
    """Predict trip minutes from pickup-known inputs only."""
    row = pd.DataFrame([{"pu_zone_id": pu, "do_zone_id": do, "pickup_hour": hour,
        "weekday": weekday, "passenger_count": passengers,
        "pair_median_distance": bundle["pair_dist"].get((pu,do), bundle["pair_dist"].get("global",2.5)),
        "pu_target": bundle["pu_target"].get(pu, bundle["global_mean"]),
        "do_target": bundle["do_target"].get(do, bundle["global_mean"]),
        "is_weekend": int(weekday>=5), "hour_sin": np.sin(2*np.pi*hour/24),
        "hour_cos": np.cos(2*np.pi*hour/24)}])[FEATURES]
    return float(np.clip(np.expm1(bundle["models"][model_name].predict(row)[0]), 1, 180))

# speed_mph is shown in the table but excluded from the forest: it is derived from
# duration/distance (redundant) and its real extremes drown out fare anomalies.
ANOM_FEATURES = ["duration_min","trip_distance","fare_amount","fare_per_mile"]
def anomalies(con, n_fit=80000, contamination=0.01, seed=42, where="TRUE", params=()):
    """Isolation Forest on log features. The injection test uses 20,000 trips the forest never saw."""
    df = con.execute(f"""SELECT pickup_time, pickup_zone, dropoff_zone, {','.join(ANOM_FEATURES)}, speed_mph, total_amount
        FROM trips WHERE {where} ORDER BY hash(pickup_time, pu_zone_id) LIMIT {int(n_fit) + 20000}""", list(params)).fetchdf()
    if len(df) < 1000: raise ValueError("fewer than 1,000 trips match the filters")
    n_held = min(20000, len(df) // 4)
    held, df = df.tail(n_held).copy(), df.head(len(df) - n_held).copy()
    raw = np.log1p(df[ANOM_FEATURES].clip(lower=0))
    scaler = StandardScaler().fit(raw)
    X = scaler.transform(raw)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1)
    df["anomaly_score"] = -iso.fit(X).score_samples(X)
    flagged = df.sort_values("anomaly_score", ascending=False).head(50)
    # Injection test: 100 fake odd trips in a held-out 20k sample; how many rank top 1%?
    rng = np.random.default_rng(seed)
    fake = pd.DataFrame({"duration_min": rng.uniform(3,8,100), "trip_distance": rng.uniform(0.5,1.5,100),
        "fare_amount": rng.uniform(150,250,100)})
    fake["speed_mph"] = fake["trip_distance"]/(fake["duration_min"]/60)
    fake["fare_per_mile"] = fake["fare_amount"]/fake["trip_distance"]
    scores_held = -iso.score_samples(scaler.transform(np.log1p(held[ANOM_FEATURES].clip(lower=0))))
    scores_fake = -iso.score_samples(scaler.transform(np.log1p(fake[ANOM_FEATURES].clip(lower=0))))
    threshold = np.quantile(np.concatenate([scores_held, scores_fake]), 0.99)
    detected = int((scores_fake >= threshold).sum())
    typical = df[ANOM_FEATURES + ["speed_mph"]].median().round(2).to_dict()
    background = df.head(3000)
    plot = pd.concat([flagged.assign(flagged=True), background[~background.index.isin(flagged.index)].assign(flagged=False)])
    return flagged, plot, typical, {"injected": 100, "detected_in_top_1pct": detected,
                     "detection_rate": detected/100, "fit_rows": len(df), "held_out_rows": len(held)}
