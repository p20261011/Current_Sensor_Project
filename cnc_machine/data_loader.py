"""
cnc_machine/data_loader.py
Load one CNC instance (machine_id=1) from the predictive-maintenance
dataset (archive/predictive_maintenance_v3.csv) -- a synthetic multi-sensor
recording for 20 machines across 4 types (CNC, Pump, Compressor, Robotic
Arm; 5 instances each). Per the "only current sensor data will be available
in production" decision, every other channel (vibration, temperature,
pressure, rpm, the failure/maintenance columns) is discarded; only the
current reading is kept, same as every other machine package in this
project.

Key facts about the source data:
  - One CSV bundles all 20 machines together via a machine_id column --
    this loader filters to ONE instance (machine_id=1, a CNC) as a first
    test of this new data shape before deciding whether to onboard the
    rest.
  - current_phase_avg never reads 0 for this machine -- it idles around
    ~4-6A, runs "normal" around ~10-18A, and briefly spikes to "peak"
    ~25-35A. There is NO genuine off state in this recording (confirmed:
    global min 4.00A against a max of 28.78A, nowhere near zero) --
    unlike every other machine onboarded so far, which all have a real
    off/idle floor.
  - current_phase_avg has scattered missing readings (~3% of this
    machine's rows) -- these are dropped rather than filled with 0, since
    0 isn't a real value this sensor ever reports.
  - Timestamps are irregular (median ~16 minutes between readings, with
    occasional multi-hour gaps) -- sample_rate is still derived from the
    median gap, same approach every other loader in this project uses.
"""

from __future__ import annotations

import pandas as pd

MACHINE_ID = 1


def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df[df["machine_id"] == MACHINE_ID].copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["i_avg"] = pd.to_numeric(df["current_phase_avg"], errors="coerce")
    df = df.dropna(subset=["i_avg"])

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp_str"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[["timestamp", "timestamp_str", "i_avg"]]
