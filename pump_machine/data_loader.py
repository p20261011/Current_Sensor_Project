"""
pump_machine/data_loader.py
Load one Pump instance (machine_id=6) from the predictive-maintenance
dataset (archive/predictive_maintenance_v3.csv) -- see cnc_machine/data_loader.py
for the shared background on this CSV's shape (20 machines, 4 types, 5
instances each; only current_phase_avg is kept, matching the
"only current sensor data available in production" decision).

This machine exists specifically as the ML-generalization demo: its
states are NOT calibrated from its own recording (unlike every other
machine in this project). They come from auto_calibration/ml_classifier.py,
a model trained ONLY on the other three machine types (CNC, Compressor,
Robotic Arm) -- this Pump's machine_type is entirely held out of training,
so classifying it is the real test of whether the model generalizes to a
machine it has never seen, not just a machine_id it hasn't seen.
"""

from __future__ import annotations

import pandas as pd

MACHINE_ID = 6


def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df[df["machine_id"] == MACHINE_ID].copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["i_avg"] = pd.to_numeric(df["current_phase_avg"], errors="coerce")
    df = df.dropna(subset=["i_avg"])

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp_str"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[["timestamp", "timestamp_str", "i_avg"]]
