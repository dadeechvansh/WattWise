"""Makes FAKE data in the same format as the Kaggle LEAD file, so you can test the code without the real file.
These numbers mean nothing about real performance.

    python make_sample_data.py                       -> data/sample.csv
    python make_sample_data.py --buildings 200 --days 366 --out data/big_sample.csv
"""
import argparse
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--buildings", type=int, default=20)
parser.add_argument("--days", type=int, default=150)
parser.add_argument("--out", default="data/sample.csv")
args = parser.parse_args()
rng = np.random.default_rng(7)

times = pd.date_range("2016-01-01", periods=args.days * 24, freq="h")
hour, weekday = times.hour.to_numpy(), times.dayofweek.to_numpy()
frames = []
for b in range(args.buildings):
    start, end = [(8, 18), (7, 22), (6, 20)][b % 3]
    working = ((hour >= start) & (hour < end)).astype(float)
    daily = 0.35 + 0.65 * working
    weekend = np.where(weekday >= 5, 0.5, 1.0)
    level = rng.uniform(20, 120)
    reading = level * daily * weekend * rng.normal(1, 0.09, len(times)) * np.repeat(rng.normal(1, 0.07, args.days), 24)
    label = np.zeros(len(times), dtype=int)
    for _ in range(args.days // 6):                       # roughly one problem every 6 days
        s = rng.integers(24, len(times) - 80)
        kind = rng.choice(["spike", "drop", "long"], p=[0.4, 0.25, 0.35])
        length = {"spike": rng.integers(1, 4), "drop": rng.integers(2, 8), "long": rng.integers(10, 40)}[kind]
        factor = {"spike": rng.uniform(1.4, 2.4), "drop": rng.uniform(0, 0.45), "long": rng.uniform(1.25, 1.7)}[kind]
        reading[s:s + length] *= factor
        label[s:s + length] = 1
    frames.append(pd.DataFrame({"building_id": 100 + b, "timestamp": times,
                                "meter_reading": reading.round(3), "anomaly": label}))
data = pd.concat(frames, ignore_index=True)
data.to_csv(args.out, index=False)
open(args.out + ".FAKE", "w").write("fake data made by make_sample_data.py\n")
print(f"wrote {args.out}: {len(data):,} rows, anomaly rate {data['anomaly'].mean():.2%}")
