"""PyTorch trip-time network with zone embeddings, compared on the same test trips as ml/models.py.

Run separately (Colab GPU or a laptop): pip install torch, then python ml/train_torch.py
Split: train Oct 1-20, early stopping on Oct 21-25, one final test on Oct 26-31.
Writes ml/torch_results.json, which the Predict tab shows when it exists.
"""
import argparse, copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_layer.core import connect, ensure_data
from ml.models import fetch, pair_median_distances

N_ZONES = 266   # TLC zone IDs run from 1 to 265

class TripTimeNet(nn.Module):
    """Zone IDs become learned vectors, joined with numeric inputs, then dense layers -> log minutes."""
    def __init__(self, n_numeric, emb=16):
        super().__init__()
        self.pu, self.do = nn.Embedding(N_ZONES, emb), nn.Embedding(N_ZONES, emb)
        self.net = nn.Sequential(
            nn.Linear(emb * 2 + n_numeric, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    def forward(self, pu, do, numeric):
        return self.net(torch.cat([self.pu(pu), self.do(do), numeric], dim=1)).squeeze(1)

def numeric_inputs(df, pair):
    """Inputs known at pickup. No meter distance, fare or drop-off time."""
    angle = 2 * np.pi * df["pickup_hour"] / 24
    dist = [pair.get((a, b), pair["global"]) for a, b in zip(df["pu_zone_id"], df["do_zone_id"])]
    return np.column_stack([np.sin(angle), np.cos(angle), df["weekday"], df["weekday"] >= 5,
                            df["passenger_count"], np.log1p(dist)]).astype("float32")

def train(con, n_train=1_000_000, epochs=30, batch=4096, patience=4, seed=42):
    """Train with early stopping and return (metrics, history)."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pair = pair_median_distances(con)
    frames = [fetch(con, "pickup_date <= DATE '2026-10-20'", n_train),
              fetch(con, "pickup_date BETWEEN DATE '2026-10-21' AND DATE '2026-10-25'", 60000),
              fetch(con, "pickup_date >= DATE '2026-10-26'", 60000)]
    nums = [numeric_inputs(f, pair) for f in frames]
    mean, std = nums[0].mean(0), nums[0].std(0) + 1e-6      # scaling from training data only
    sets = [(torch.tensor(f["pu_zone_id"].to_numpy("int64")).to(device), torch.tensor(f["do_zone_id"].to_numpy("int64")).to(device),
             torch.tensor((n - mean) / std).to(device),
             torch.tensor(np.log1p(f["duration_min"].to_numpy("float32"))).to(device)) for f, n in zip(frames, nums)]
    model = TripTimeNet(nums[0].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.HuberLoss()
    tr, va, te = sets
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train(); order = torch.randperm(len(tr[3]), device=device); total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            if len(idx) < 2: continue                         # BatchNorm needs two rows
            loss = loss_fn(model(tr[0][idx], tr[1][idx], tr[2][idx]), tr[3][idx])
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad(): val = loss_fn(model(*va[:3]), va[3]).item()
        history.append({"epoch": epoch, "train_loss": round(total / len(order), 5), "val_loss": round(val, 5)})
        print(history[-1])
        if val < best - 1e-5: best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): pred = np.expm1(model(*te[:3]).cpu().numpy()).clip(1, 180)
    y = frames[2]["duration_min"].to_numpy()
    return {"MAE_min": round(float(mean_absolute_error(y, pred)), 3),
            "RMSE_min": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
            "R2": round(float(r2_score(y, pred)), 4)}, history, [len(f) for f in frames]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=1_000_000)
    args = ap.parse_args()
    trip, zone, is_sample = ensure_data()
    metrics, history, sizes = train(connect(trip, zone), args.rows)
    out = {"model": "PyTorch MLP with zone embeddings", "is_sample": is_sample, "metrics": metrics,
           "rows_train_val_test": sizes, "history": history}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "torch_results.json"), "w") as f: json.dump(out, f, indent=1)
    print(metrics)
