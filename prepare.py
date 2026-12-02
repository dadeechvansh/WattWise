"""Step 1: load the CSV, clean it, and split it by time (oldest -> newest)."""
import pandas as pd

TRAIN_SHARE = 0.70   # oldest 70% of the timeline is used to learn
VAL_SHARE = 0.15     # next 15% is used to choose the alert threshold; the newest 15% is the test


def load(path, nrows=None):
    """Read the CSV and keep only usable rows."""
    df = pd.read_csv(path, nrows=nrows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["building_id", "timestamp", "meter_reading", "anomaly"])
    df = df[df["meter_reading"] >= 0]
    df["anomaly"] = df["anomaly"].astype(int)
    return df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)


def split_dates(df):
    """The two dates that cut the timeline into train | validation | test."""
    times = df["timestamp"].sort_values().reset_index(drop=True)
    train_end = times.iloc[int(len(times) * TRAIN_SHARE)]
    val_end = times.iloc[int(len(times) * (TRAIN_SHARE + VAL_SHARE))]
    return train_end, val_end


def label_split(timestamps, train_end, val_end):
    """Return 'train', 'val' or 'test' for every timestamp."""
    part = pd.Series("test", index=timestamps.index)
    part[timestamps < val_end] = "val"
    part[timestamps < train_end] = "train"
    return part
