"""
cnc_ml_demo/data_loader.py
Load one CNC instance (machine_id=2) from the predictive-maintenance
dataset (archive/predictive_maintenance_v3.csv) -- see cnc_machine/data_loader.py
for the shared background on this CSV's shape.

This machine is the "CNC held out" leg of the ML-generalization demo: its
states come from auto_calibration/ml_classifier.py, a model trained ONLY on
the other three machine types (Pump, Compressor, Robotic Arm). This CNC's
machine_type is entirely held out of training, so classifying it is the
real test of generalization, not just a new machine_id.

machine_id=2 is used here (not 1) to keep this demo separate from
cnc_machine's own GMM-based calibration on machine_id=1.
"""

from __future__ import annotations

import pandas as pd

MACHINE_ID = 2


def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df[df["machine_id"] == MACHINE_ID].copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["i_avg"] = pd.to_numeric(df["current_phase_avg"], errors="coerce")
    df = df.dropna(subset=["i_avg"])

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp_str"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[["timestamp", "timestamp_str", "i_avg"]]
