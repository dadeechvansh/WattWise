"""Runs the whole pipeline, in order, and saves everything the dashboard needs.

    python train.py --data data/train.csv --real        (your real Kaggle LEAD file)
    python train.py --data data/sample.csv              (fake demo data, only to test the code)
"""
import argparse
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from prepare import load, split_dates, label_split
from features import learn_normal, add_features, FEATURES
from model import train_model, pick_threshold, evaluate, old_version
from events import find_events, check_events

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/sample.csv")
parser.add_argument("--out", default="results")
parser.add_argument("--tariff", type=float, default=8.0, help="assumed price in rupees per kWh")
parser.add_argument("--building-history", action="store_true",
                    help="add each building's past anomaly rate (training period only) as a feature")
parser.add_argument("--real", action="store_true", help="refuse to run if the file is the fake sample data")
args = parser.parse_args()

fake = os.path.exists(args.data + ".FAKE")
if args.real and fake:
    sys.exit("This is the fake sample file. Use the real Kaggle LEAD train.csv.")
os.makedirs(args.out, exist_ok=True)

# ---- Step 1: load and split by time --------------------------------------------------------
df = load(args.data)
train_end, val_end = split_dates(df)
print(f"{len(df):,} rows, {df['building_id'].nunique()} buildings, "
      f"{df['anomaly'].mean():.2%} labelled anomalies" + ("   [FAKE DATA]" if fake else ""))

# ---- Steps 2-3: learn normal from the training period only, then build features ------------
normal = learn_normal(df[df["timestamp"] < train_end])
data = add_features(df, normal)
data["part"] = label_split(data["timestamp"], train_end, val_end)
train, val, test = (data[data["part"] == p] for p in ("train", "val", "test"))
columns = list(FEATURES)
if args.building_history:
    # how often did each building have anomalies in the TRAINING period only?
    in_train = data[data["part"] == "train"]
    rate = in_train.groupby("building_id")["anomaly"].mean()
    data["fault_history"] = data["building_id"].map(rate).fillna(in_train["anomaly"].mean())
    columns.append("fault_history")
train, val, test = (data[data["part"] == p] for p in ("train", "val", "test"))
print(f"train {len(train):,} | validation {len(val):,} | test {len(test):,}")

# ---- Step 4: train, choose the threshold on validation, score once on test -----------------
print("training ...", flush=True)
model = train_model(train, columns)
threshold = pick_threshold(val["anomaly"], model.predict_proba(val[columns])[:, 1])
data["score"] = model.predict_proba(data[columns])[:, 1]
data["flag"] = (data["score"] >= threshold).astype(int)
test = data[data["part"] == "test"]
y = test["anomaly"].to_numpy()

results = {
    "predict 'all normal'": evaluate(y, np.zeros(len(y), dtype=int)),
    "WattWise 1.0 (Isolation Forest)": old_version(train, test),
    "WattWise (new)": evaluate(y, test["flag"].to_numpy(), test["score"].to_numpy()),
}

# which features matter most? (shuffle one feature and see how much the score drops)
sample = val.sample(min(50000, len(val)), random_state=0)
shuffled = permutation_importance(model, sample[columns], sample["anomaly"], scoring="average_precision",
                                  n_repeats=3, random_state=0, n_jobs=-1)
importance = pd.Series(shuffled.importances_mean, index=columns).sort_values(ascending=False)

# ---- Step 5: events and waste on the test period ---------------------------------------------
events = find_events(test, args.tariff)
event_scores = check_events(test, events)
waste = {"kwh": float(events["waste_kwh"].sum()) if len(events) else 0.0,
         "inr": float(events["cost_inr"].sum()) if len(events) else 0.0,
         "tariff": args.tariff}

# ---- save -----------------------------------------------------------------------------------
data[["building_id", "timestamp", "meter_reading", "expected", "spread", "score", "flag", "anomaly", "part"]] \
    .to_csv(f"{args.out}/predictions.csv", index=False)
events.to_csv(f"{args.out}/events.csv", index=False)
if len(events):
    by_building = events.groupby("building_id")[["waste_kwh", "cost_inr"]].sum().sort_values("cost_inr", ascending=False)
    by_building.insert(0, "events", events.groupby("building_id").size())
    by_building.to_csv(f"{args.out}/waste_by_building.csv")
joblib.dump({"normal": normal, "model": model, "threshold": threshold}, f"{args.out}/model.joblib")

with open(args.data, "rb") as f:
    fingerprint = hashlib.sha256(f.read()).hexdigest()
summary = {
    "data_file": os.path.basename(args.data), "sha256": fingerprint, "fake_data": fake,
    "rows": int(len(df)), "buildings": int(df["building_id"].nunique()),
    "dates": [str(df["timestamp"].min()), str(df["timestamp"].max())],
    "split": {"train_until": str(train_end), "validation_until": str(val_end)},
    "test_anomaly_rate": float(y.mean()), "threshold": threshold,
    "results": results, "events": event_scores, "waste": waste,
    "importance": importance.head(10).round(4).to_dict(),
}
json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)

# ---- print ----------------------------------------------------------------------------------
print(f"\nTEST PERIOD (the newest 15% of time, never used for training): {y.mean():.2%} anomalies")
print(f"{'':34s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'avg prec':>9s}")
for name, r in results.items():
    ap = f"{r['avg_precision']:.3f}" if r["avg_precision"] is not None else "-"
    print(f"{name:34s} {r['precision']:9.3f} {r['recall']:7.3f} {r['f1']:6.3f} {ap:>9s}")
print("\nTop features:", ", ".join(importance.head(6).index))
print("Events:", json.dumps(event_scores, default=float))
print(f"Estimated waste: {waste['kwh']:,.0f} kWh = Rs {waste['inr']:,.0f} (assuming Rs {args.tariff}/kWh)")
print(f"Saved to {args.out}/")
