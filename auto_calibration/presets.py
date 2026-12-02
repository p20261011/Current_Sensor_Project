"""
auto_calibration/presets.py
Single source of truth for "which machine_id maps to which recording and
loader" -- calibration_app.py, live_state_app.py, and mobile_api/main.py all
need this exact mapping, and keeping three separate copies in sync is
exactly how the Milling/Robo profile mixup happened (a mismatched id in one
copy silently pointed at the wrong data). One dict, one dispatch function.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MACHINE_PRESETS = {
    "milling": {
        "label": "Milling Machine",
        "path": "data/milling_machine",
        "loader": "milling",
    },
    "robo": {
        "label": "EPSON Robot",
        "path": "data/robo/selec_em4m_datalog_robo_20260416.csv",
        "loader": "robo",
    },
    "mv_conveyer_cyclic": {
        "label": "MV Conveyer (Cyclic Run)",
        "path": "data/mv_conveyor_updated_data/Cyclic_Run_MV_Conveyer.csv",
        "loader": "mv_conveyer",
    },
    "mv_conveyer_stoprun": {
        "label": "MV Conveyer (Stop and Run)",
        "path": "data/mv_conveyor_updated_data/Stop_and_Run_MV_Conveyer.csv",
        "loader": "mv_conveyer",
    },
    "wave_soldering": {
        "label": "Wave Soldering Furnace",
        "path": "data/Current Data Final - Soldering Furnace - Sheet1.csv",
        "loader": "wave_soldering",
    },
    "bulb": {
        "label": "Bulb Circuit",
        "path": "data/bulb/BulbDataset.ods",
        "loader": "bulb",
    },
    "current_transformer": {
        "label": "Current Transformer",
        "path": "data/current_transformer/CurrentTransformerDataset.xlsx",
        "loader": "current_transformer",
    },
    "induction_motor": {
        "label": "Induction Motor",
        "path": "data/induction_motor_ct/InductionMotorDataset.xlsx",
        "loader": "induction_motor_ct",
    },
    "cnc_machine": {
        "label": "CNC Machine",
        "path": "archive/predictive_maintenance_v3.csv",
        "loader": "cnc_machine",
    },
}


def _load_dataframe(machine_id: str) -> pd.DataFrame:
    preset = MACHINE_PRESETS[machine_id]
    path = preset["path"]
    loader = preset["loader"]

    if loader == "milling":
        from milling.data_loader import load_data
    elif loader == "robo":
        from robo.data_loader import load_data
    elif loader == "mv_conveyer":
        from mv_conveyer.data_loader import load_data
    elif loader == "wave_soldering":
        from wave_soldering.data_loader import load_data
    elif loader == "bulb":
        from bulb.data_loader import load_data
    elif loader == "current_transformer":
        from current_transformer.data_loader import load_data
    elif loader == "induction_motor_ct":
        from induction_motor_ct.data_loader import load_data
    elif loader == "cnc_machine":
        from cnc_machine.data_loader import load_data
    else:
        raise ValueError(f"Unknown loader '{loader}' for machine '{machine_id}'")

    return load_data(path)


def load_signal_with_timestamps(machine_id: str) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (i_avg signal, sample_rate_hz, timestamps) for a preset machine_id."""
    df = _load_dataframe(machine_id)
    signal = df["i_avg"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    diffs = df["timestamp"].diff().dropna().dt.total_seconds()
    sample_rate = 1.0 / diffs.median()
    return signal, sample_rate, timestamps


def load_signal(machine_id: str) -> tuple[np.ndarray, float]:
    """Return (i_avg signal, sample_rate_hz) for a preset machine_id."""
    signal, sample_rate, _ = load_signal_with_timestamps(machine_id)
    return signal, sample_rate
