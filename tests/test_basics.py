"""Small checks that protect the things a panel will ask about. Run:  python tests/test_basics.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare import split_dates, label_split
from features import learn_normal, add_features, FEATURES
from events import merge_runs


def toy(days=30):
    """One building that uses 10 kWh every hour, plus a little noise."""
    times = pd.date_range("2016-01-01", periods=24 * days, freq="h")
    noise = np.random.default_rng(0).normal(0, 1, len(times))
    return pd.DataFrame({"building_id": 1, "timestamp": times, "meter_reading": 10 + noise, "anomaly": 0})


def test_split_is_in_time_order():
    df = toy()
    train_end, val_end = split_dates(df)
    part = label_split(df["timestamp"], train_end, val_end)
    assert df[part == "train"]["timestamp"].max() < df[part == "val"]["timestamp"].min()
    assert df[part == "val"]["timestamp"].max() < df[part == "test"]["timestamp"].min()


def test_normal_is_learned_from_training_only():
    df = toy()
    train = df.iloc[:24 * 15]
    future = df.iloc[24 * 15:].copy()
    changed = future.assign(meter_reading=999.0)           # pretend the future looks completely different
    normal = learn_normal(train)
    a = add_features(future, normal)["expected"].to_numpy()
    b = add_features(changed, normal)["expected"].to_numpy()
    assert np.allclose(a, b)                               # the baseline did not move


def test_features_use_only_the_past():
    df = toy()
    normal = learn_normal(df.iloc[:24 * 15])
    before = add_features(df, normal)
    altered = df.copy()
    altered.loc[24 * 20:, "meter_reading"] = 999.0         # change only the later days
    after = add_features(altered, normal)
    cut = 24 * 20
    assert np.allclose(before.loc[:cut - 1, FEATURES].to_numpy(), after.loc[:cut - 1, FEATURES].to_numpy())


def test_events_join_small_gaps():
    flags = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1], dtype=bool)
    assert merge_runs(flags, gap=1) == [(1, 4), (8, 8)]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
