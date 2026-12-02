"""Steps 2 and 3: learn what 'normal' looks like, then describe how far each reading is from it.

Every feature uses only the current and EARLIER readings of the same building,
so nothing from the future leaks in (and the same code could run on a live stream)."""
import numpy as np
import pandas as pd

MIN_POINTS = 3  # a (building, hour, weekday/weekend) group needs this many readings to be trusted

FEATURES = [
    "log_reading", "building_level", "hour_sin", "hour_cos", "weekend",
    "z", "pct_change", "log_ratio",
    "z_mean_6", "z_std_6", "z_mean_24", "z_max_6", "z_max_24", "run_length",
    "ratio_mean_168", "ratio_std_24",
    "change_1h", "change_24h", "change_168h",
    "is_zero", "zero_share_24", "is_flat",
]


def _add_time_columns(df):
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
    return df


def _typical_and_spread(df, keys):
    """Median reading, and a robust 'spread' (median absolute deviation, scaled like a standard deviation)."""
    group = df.groupby(keys)["meter_reading"]
    table = pd.DataFrame({"expected": group.median(), "n": group.size()})
    distance = (df["meter_reading"] - group.transform("median")).abs()
    table["spread"] = distance.groupby([df[k] for k in keys]).median() * 1.4826
    return table


def learn_normal(train):
    """Learn the usual reading for each building, hour of day and weekday/weekend.
    Call this with TRAINING data only."""
    t = _add_time_columns(train)
    by_hour = _typical_and_spread(t, ["building_id", "hour", "weekend"])
    by_building = _typical_and_spread(t, ["building_id"])  # backup when an hour has too little history
    return by_hour, by_building


def _rolling(d, column, window, how):
    """Rolling statistic over the last `window` readings of each building (past only)."""
    def run(s):
        return getattr(s.rolling(window, min_periods=1), how)()
    return d.groupby("building_id")[column].transform(run)


def add_features(df, normal):
    by_hour, by_building = normal
    d = _add_time_columns(df)
    d = d.join(by_hour, on=["building_id", "hour", "weekend"])
    d = d.join(by_building.add_prefix("b_"), on="building_id")

    # use the building-wide value where the hour-specific one is missing or thin
    thin = d["n"].isna() | (d["n"] < MIN_POINTS)
    d["expected"] = np.where(thin, d["b_expected"], d["expected"])
    d["spread"] = np.where(thin, d["b_spread"], d["spread"])
    d = d.dropna(subset=["expected", "spread"])           # building never seen in training: no baseline
    d["spread"] = np.maximum(d["spread"], 0.05 * np.maximum(d["expected"], 1e-6))
    d = d.sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    reading = d["meter_reading"]
    by_b = d.groupby("building_id")["meter_reading"]

    # how far from normal is this reading?
    d["z"] = (reading - d["expected"]) / d["spread"]
    d["pct_change"] = 100 * (reading - d["expected"]) / np.maximum(d["expected"], 1e-6)
    d["log_ratio"] = np.log1p(reading) - np.log1p(d["expected"])
    d["log_reading"] = np.log1p(reading)
    d["building_level"] = np.log1p(d["b_expected"])
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)

    # what has happened over the last few hours?
    d["z_mean_6"] = _rolling(d, "z", 6, "mean")
    d["z_std_6"] = _rolling(d, "z", 6, "std").fillna(0)
    d["z_mean_24"] = _rolling(d, "z", 24, "mean")
    d["abs_z"] = d["z"].abs()
    d["z_max_6"] = _rolling(d, "abs_z", 6, "max")
    d["z_max_24"] = _rolling(d, "abs_z", 24, "max")
    d["ratio_mean_168"] = _rolling(d, "log_ratio", 168, "mean")
    d["ratio_std_24"] = _rolling(d, "log_ratio", 24, "std").fillna(0)

    # how many readings in a row have been far from normal?
    far = (d["abs_z"] > 2).astype(int)
    new_run = (far != far.groupby(d["building_id"]).shift()).cumsum()
    d["run_length"] = far.groupby([d["building_id"], new_run]).cumsum() * far

    # change compared with 1 hour, 1 day and 1 week earlier
    for hours, name in [(1, "change_1h"), (24, "change_24h"), (168, "change_168h")]:
        change = (reading - by_b.shift(hours)) / (d["expected"] + 1e-6)
        d[name] = change.fillna(0).clip(-20, 20)

    # dead or stuck meter signs
    d["is_zero"] = (reading == 0).astype(float)
    d["zero_share_24"] = _rolling(d, "is_zero", 24, "mean")
    flat = by_b.transform(lambda s: s.rolling(6, min_periods=3).std())
    d["is_flat"] = (flat.fillna(1) == 0).astype(float)
    return d
