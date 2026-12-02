"""Live stream: replays the held-out period one hour at a time and detects anomalies as each reading arrives.

For every new reading the program keeps only a short memory of that building's recent past, builds the same
features as train.py, asks the saved model for a score, and opens or closes an event. Nothing from the future is used.

Run train.py first, then:
    python stream.py                                  (the 4 buildings with the most anomalies in the test period)
    python stream.py --buildings 148 121 1319 --delay 0.2
Open the 'Live stream' tab in the dashboard while it runs.
"""
import argparse
import json
import os
import sys
import time

import joblib
import pandas as pd

from prepare import load
from features import add_features, FEATURES
from events import severity, describe, GAP

MEMORY = 250  # how many past readings of each building we keep (the features look back at most 168)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/train.csv")
parser.add_argument("--results", default="results")
parser.add_argument("--buildings", nargs="*", type=int, help="building ids to stream")
parser.add_argument("--delay", type=float, default=0.3, help="seconds to wait between hours")
parser.add_argument("--hours", type=int, default=None, help="stop after this many hours of stream")
parser.add_argument("--tariff", type=float, default=8.0)
args = parser.parse_args()

# ---- load what train.py saved -----------------------------------------------------------------
saved = joblib.load(f"{args.results}/model.joblib")
normal, model, threshold = saved["normal"], saved["model"], saved["threshold"]
if model.n_features_in_ != len(FEATURES):
    sys.exit("The saved model used extra features (--building-history). Re-run train.py without that option.")
summary = json.load(open(f"{args.results}/summary.json"))
val_end = pd.Timestamp(summary["split"]["validation_until"])

if not args.buildings:
    pred = pd.read_csv(f"{args.results}/predictions.csv", usecols=["building_id", "part", "anomaly"])
    test_part = pred[pred["part"] == "test"]
    args.buildings = test_part.groupby("building_id")["anomaly"].sum().nlargest(4).index.tolist()

df = load(args.data)
df = df[df["building_id"].isin(args.buildings)]
memory = {b: df[(df["building_id"] == b) & (df["timestamp"] < val_end)].tail(MEMORY) for b in args.buildings}
stream = df[df["timestamp"] >= val_end]
print(f"Streaming buildings {args.buildings} from {val_end:%d %b %Y} (the held-out period).  Ctrl+C to stop.")

readings_file = f"{args.results}/live_readings.csv"
events_file = f"{args.results}/live_events.csv"
for path in (readings_file, events_file):
    if os.path.exists(path):
        os.remove(path)

events, open_event = [], {}   # open_event[building] = the event that is still running


def summarise(ev):
    """Numbers for an event, using the readings from its first to its last flagged reading."""
    rows = ev["rows"][: len(ev["rows"]) - ev["quiet"]]
    expected = sum(r.expected for r in rows)
    actual = sum(r.meter_reading for r in rows)
    change = 100 * (actual - expected) / max(expected, 1e-9)
    peak = max(abs(r.z) for r in rows)
    score, level = severity(peak, len(rows), change)
    extra = actual - expected
    return {
        "event_id": ev["id"], "building_id": ev["building"], "start": rows[0].timestamp, "end": rows[-1].timestamp,
        "hours": len(rows), "expected_kwh": round(expected, 2), "actual_kwh": round(actual, 2),
        "extra_kwh": round(extra, 2), "change_pct": round(change, 1), "peak_z": round(peak, 1),
        "severity_score": score, "severity": level, "waste_kwh": round(max(extra, 0), 2),
        "cost_inr": round(max(extra, 0) * args.tariff, 0), "status": ev["status"],
        "summary": describe(change, len(rows), rows[0].timestamp, actual, expected),
    }


def save_events():
    table = pd.DataFrame([summarise(e) for e in events])
    table.to_csv(events_file + ".tmp", index=False, date_format="%Y-%m-%d %H:%M:%S")
    os.replace(events_file + ".tmp", events_file)          # replace in one step so the dashboard never reads half a file


# ---- the stream ---------------------------------------------------------------------------------
hours_done = flagged_total = 0
try:
    for timestamp, arrivals in stream.groupby("timestamp"):
        for building, row in arrivals.groupby("building_id"):
            memory[building] = pd.concat([memory[building], row]).tail(MEMORY)

        # same features as in training, computed from each building's recent past
        recent = pd.concat([memory[b] for b in arrivals["building_id"].unique()])
        latest = add_features(recent, normal).groupby("building_id").tail(1).copy()
        latest = latest[latest["timestamp"] == timestamp]
        latest["score"] = model.predict_proba(latest[FEATURES])[:, 1]
        latest["flag"] = (latest["score"] >= threshold).astype(int)

        changed = False
        for r in latest.itertuples():
            ev = open_event.get(r.building_id)
            if r.flag:
                flagged_total += 1
                if ev is None:
                    ev = {"id": len(events) + 1, "building": r.building_id, "rows": [], "quiet": 0, "status": "open"}
                    events.append(ev)
                    open_event[r.building_id] = ev
                    print(f"{timestamp:%d %b %H:%M}  ALERT  building {r.building_id}: reading {r.meter_reading:.1f} "
                          f"kWh, normal is about {r.expected:.1f}")
                ev["rows"].append(r)
                ev["quiet"] = 0
                changed = True
            elif ev is not None:
                ev["rows"].append(r)
                ev["quiet"] += 1
                if ev["quiet"] > GAP:                       # quiet for long enough: the event is over
                    ev["status"] = "closed"
                    del open_event[r.building_id]
                    changed = True

        latest[["building_id", "timestamp", "meter_reading", "expected", "spread", "score", "flag", "anomaly"]] \
            .to_csv(readings_file, mode="a", header=not os.path.exists(readings_file), index=False,
                    date_format="%Y-%m-%d %H:%M:%S")      # a fixed format, even for midnight rows
        if changed:
            save_events()
        hours_done += 1
        if args.hours and hours_done >= args.hours:
            break
        time.sleep(args.delay)
except KeyboardInterrupt:
    print("\nstopped.")

print(f"\nStreamed {hours_done} hours. Flagged readings: {flagged_total}. Events: {len(events)}.")
print(f"Files: {readings_file}, {events_file}")
