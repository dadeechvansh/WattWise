"""Step 6: the dashboard. It only shows what train.py saved in results/.   Run:  streamlit run app.py"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

RESULTS = "results"
st.set_page_config(page_title="WattWise", layout="wide")
st.title("WattWise: finding wasted electricity")

if not os.path.exists(f"{RESULTS}/summary.json"):
    st.error("No results yet. Run  python train.py --data data/train.csv --real  first.")
    st.stop()


@st.cache_data
def load_results():
    summary = json.load(open(f"{RESULTS}/summary.json"))
    predictions = pd.read_csv(f"{RESULTS}/predictions.csv", parse_dates=["timestamp"])
    events = pd.read_csv(f"{RESULTS}/events.csv", parse_dates=["start", "end"])
    return summary, predictions, events


summary, predictions, events = load_results()
if summary["fake_data"]:
    st.warning("These results come from FAKE sample data. They only test the code.")

overview, building_tab, events_tab, live_tab = st.tabs(["Overview", "One building", "Events", "Live stream"])

# ---- overview: how good is it, and how much waste did it find? ----------------------------
with overview:
    waste = summary["waste"]
    a, b, c = st.columns(3)
    a.metric("Buildings", summary["buildings"])
    b.metric("Wasted energy found (test period)", f"{waste['kwh']:,.0f} kWh")
    c.metric("Estimated cost", f"Rs {waste['inr']:,.0f}", help=f"Assumes Rs {waste['tariff']}/kWh")

    st.subheader("How well does it find anomalies? Vansh & Rajyavardhan")
    table = pd.DataFrame(summary["results"]).T[["precision", "recall", "f1", "avg_precision"]].round(3)
    st.dataframe(table, width="stretch")
    st.caption(f"Only {summary['test_anomaly_rate']:.1%} of test readings are anomalies, so a model that always says "
               f"'normal' is {1 - summary['test_anomaly_rate']:.1%} accurate but useless. Precision, recall and F1 matter.")

    st.subheader("What the model looks at most")
    st.bar_chart(pd.Series(summary["importance"]))

    if os.path.exists(f"{RESULTS}/waste_by_building.csv"):
        st.subheader("Waste by building")
        st.dataframe(pd.read_csv(f"{RESULTS}/waste_by_building.csv").head(15), width="stretch", hide_index=True)

# ---- one building: reading vs normal, with alerts ------------------------------------------
with building_tab:
    building = st.selectbox("Building", sorted(predictions["building_id"].unique()))
    days = st.slider("Days to show", 3, 60, 14)
    d = predictions[(predictions["building_id"] == building) & (predictions["part"] == "test")]
    d = d[d["timestamp"] < d["timestamp"].min() + pd.Timedelta(days=days)]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(d["timestamp"], d["expected"] - 2 * d["spread"], d["expected"] + 2 * d["spread"],
                    color="#9ecae1", alpha=0.4, label="normal range")
    ax.plot(d["timestamp"], d["meter_reading"], color="#222", lw=0.9, label="reading")
    flagged = d[d["flag"] == 1]
    ax.scatter(flagged["timestamp"], flagged["meter_reading"], color="#d62828", s=14, zorder=3, label="flagged")
    ax.set_ylabel("kWh")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    fig.autofmt_xdate()
    st.pyplot(fig)

# ---- events: ranked list with plain-language explanation -----------------------------------
with events_tab:
    if events.empty:
        st.info("No events detected.")
    else:
        levels = st.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium"])
        shown = events[events["severity"].isin(levels)]
        st.dataframe(shown[["event_id", "building_id", "start", "hours", "change_pct", "waste_kwh", "cost_inr",
                            "severity"]].round({"change_pct": 1, "waste_kwh": 1, "cost_inr": 0}),
                     width="stretch", hide_index=True)
        st.download_button("Download events (CSV)", shown.to_csv(index=False), "wattwise_events.csv")
        if len(shown):
            pick = st.selectbox("Explain event", shown["event_id"])
            row = events[events["event_id"] == pick].iloc[0]
            st.markdown(f"**{row['severity']} priority.** {row['summary']}")
            st.caption("Possible causes are suggestions, not confirmed faults. Check on site before acting.")

# ---- live stream: shows what stream.py is writing right now -------------------------------------
with live_tab:
    @st.fragment(run_every=2)                      # only this block refreshes, every 2 seconds
    def show_live():
        readings_file, events_file = f"{RESULTS}/live_readings.csv", f"{RESULTS}/live_events.csv"
        if not os.path.exists(readings_file):
            st.info("Nothing streaming yet. In a second window run:  python stream.py")
            return
        live = pd.read_csv(readings_file, parse_dates=["timestamp"], on_bad_lines="skip")
        if live.empty:
            st.info("Waiting for the first reading ...")
            return
        st.caption("Replay of real held-out readings, one hour at a time. Each reading is scored using only the past.")

        buildings = sorted(live["building_id"].unique())
        pick = st.selectbox("Building", buildings, key="live_building")
        d = live[live["building_id"] == pick].tail(24 * 7)

        a, b, c = st.columns(3)
        a.metric("Latest hour", f"{live['timestamp'].max():%d %b %H:%M}")
        b.metric("Readings processed", f"{len(live):,}")
        c.metric("Flagged so far", int(live["flag"].sum()))

        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.fill_between(d["timestamp"], d["expected"] - 2 * d["spread"], d["expected"] + 2 * d["spread"],
                        color="#9ecae1", alpha=0.4, label="normal range")
        ax.plot(d["timestamp"], d["meter_reading"], color="#222", lw=0.9, label="reading")
        hit = d[d["flag"] == 1]
        ax.scatter(hit["timestamp"], hit["meter_reading"], color="#d62828", s=14, zorder=3, label="flagged")
        ax.set_ylabel("kWh")
        ax.legend(loc="upper left", ncol=3, fontsize=8)
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)

        if os.path.exists(events_file):
            live_events = pd.read_csv(events_file, parse_dates=["start", "end"], on_bad_lines="skip")
            if len(live_events):
                st.metric("Events still open", int((live_events["status"] == "open").sum()))
                st.dataframe(live_events.sort_values("start", ascending=False)[
                    ["event_id", "building_id", "start", "hours", "change_pct", "cost_inr", "severity", "status"]]
                    .round({"change_pct": 1, "cost_inr": 0}), width="stretch", hide_index=True)

    show_live()
