"""Step 5: turn flagged readings into events, then price the waste."""
import numpy as np
import pandas as pd

GAP = 2  # flagged readings separated by at most this many normal ones belong to the same event


def merge_runs(flags, gap=GAP):
    """Positions (first, last) of each group of True values, joining groups that are close together."""
    positions = np.flatnonzero(flags)
    if len(positions) == 0:
        return []
    runs, first, last = [], positions[0], positions[0]
    for p in positions[1:]:
        if p - last - 1 > gap:
            runs.append((first, last))
            first = p
        last = p
    runs.append((first, last))
    return runs


def severity(peak_z, hours, avg_change_pct):
    """0-100 score: 40% how extreme, 30% how long, 30% how big. Only used to rank alerts."""
    score = 100 * (0.4 * min(peak_z / 10, 1) + 0.3 * min(hours / 24, 1) + 0.3 * min(abs(avg_change_pct) / 150, 1))
    level = "High" if score >= 70 else "Medium" if score >= 40 else "Low"
    return round(score, 1), level


def describe(change_pct, hours, start, actual, expected):
    """One plain sentence about the event, with a possible cause (never a confirmed one)."""
    direction = "above" if change_pct > 0 else "below"
    text = f"{abs(change_pct):.0f}% {direction} normal for {hours} h, starting {start:%d %b %H:%M}. "
    if actual < 0.1 * expected:
        return text + "Reading fell to almost zero: check for a power cut or a meter fault."
    if change_pct > 0:
        return text + "Possible cause: equipment left on or running outside normal hours. Rule out a meter error first."
    return text + "Possible cause: part of the load is off, or the meter is under-reading."


def find_events(df, tariff):
    """df needs: building_id, timestamp, meter_reading, expected, z, flag. Returns one row per event."""
    rows = []
    for building, g in df.sort_values("timestamp").groupby("building_id"):
        g = g.reset_index(drop=True)
        for first, last in merge_runs(g["flag"].to_numpy().astype(bool)):
            part = g.iloc[first:last + 1]
            expected, actual = part["expected"].sum(), part["meter_reading"].sum()
            change = 100 * (actual - expected) / max(expected, 1e-9)
            hours = len(part)
            peak = float(part["z"].abs().max())
            score, level = severity(peak, hours, change)
            extra = actual - expected
            rows.append({
                "building_id": building, "start": part["timestamp"].iloc[0], "end": part["timestamp"].iloc[-1],
                "hours": hours, "expected_kwh": expected, "actual_kwh": actual, "extra_kwh": extra,
                "change_pct": change, "peak_z": peak, "severity_score": score, "severity": level,
                "waste_kwh": max(extra, 0.0), "cost_inr": max(extra, 0.0) * tariff,
                "real_share": float(part["anomaly"].mean()),   # how much of the event overlaps labelled anomalies
                "summary": describe(change, hours, part["timestamp"].iloc[0], actual, expected),
            })
    events = pd.DataFrame(rows)
    if len(events):
        events = events.sort_values("severity_score", ascending=False).reset_index(drop=True)
        events.insert(0, "event_id", range(1, len(events) + 1))
    return events


def check_events(df, events):
    """Event-level scores: how many real anomaly episodes did we catch, and how many alerts were real?"""
    episodes = caught = 0
    for _, g in df.sort_values("timestamp").groupby("building_id"):
        flagged = g["flag"].to_numpy()
        for first, last in merge_runs(g["anomaly"].to_numpy().astype(bool)):
            episodes += 1
            caught += int(flagged[first:last + 1].any())
    alerts = len(events)
    real_alerts = int((events["real_share"] > 0).sum()) if alerts else 0
    return {
        "real_episodes": episodes, "episodes_caught": caught,
        "episode_recall": caught / episodes if episodes else None,
        "alerts": alerts, "alerts_that_were_real": real_alerts,
        "alert_precision": real_alerts / alerts if alerts else None,
    }
