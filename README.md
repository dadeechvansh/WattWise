# WattWise: AI-based energy consumption anomaly detection

**Live demo:** https://watttwise.streamlit.app/

A **software** project (no hardware built) that finds unusual hourly electricity readings in real building meter data
(Kaggle LEAD, 200 buildings, 1.64 million readings) and shows them in a Streamlit dashboard.

## Result (strict time-ordered test, newest 15% of time, never used for training)

| | Precision | Recall | F1 |
|---|---|---|---|
| WattWise 1.0 (Isolation Forest) | 0.065 | 0.589 | 0.117 |
| WattWise (gradient boosting, per-building baseline) | 0.696 | 0.526 | 0.599 |

## How it works
`prepare.py` loads and splits by time, `features.py` learns the normal pattern and builds 22 past-only features,
`model.py` trains and measures, `events.py` joins flags into events with severity and cost, `train.py` runs the pipeline,
`stream.py` replays held-out readings hour by hour, `app.py` is the dashboard.

## Run
```
pip install -r requirements.txt
python train.py --data data/train.csv --real    # needs the Kaggle LEAD train.csv in data/
python stream.py                                # optional live replay (second window)
python -m streamlit run app.py
```
The `results/` folder in this repo holds the saved results (test period only) so the dashboard works without the dataset.
The "Live stream" tab needs `stream.py` running locally.

## Limitations
Recall 0.53, event-alert precision 0.37, weak on flat-lined meters, needs labels, unseen buildings not tested,
and the waste cost (Rs 8/kWh assumed) is a rough estimate. Hardware (CT sensor, ESP32, MQTT) is a future plan only.
