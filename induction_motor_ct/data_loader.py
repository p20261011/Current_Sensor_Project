"""
induction_motor_ct/data_loader.py
Load and preprocess the "induction motor" dataset from the same CT-clamp
hardware setup used for the current-transformer recording
(InductionMotorDataset.xlsx).

Named *_ct (not induction_motor) to avoid colliding with the existing
induction_motor/ package, which loads a different, unrelated Mendeley
induction-motor current-signature dataset.

Key facts about the source data -- identical shape to
current_transformer/data_loader.py's source, same logger:
  - A single Excel sheet with columns: time, V, I_A, Isec_mA, P_W, S_VA,
    Q_VAR, PF, F_Hz, E_kWh.
  - Rows are already chronological (ascending) with proper
    "YYYY-MM-DD HH:MM:SS" timestamps.
  - I_A (the clamp's primary-side current, in Amps) is the i_avg-equivalent
    classification channel. This recording shows a real 0A off tail at the
    end PLUS two distinct nonzero running levels beforehand (an idling
    motor vs. one actually driving a load) -- see
    auto_calibration.calibrate.auto_calibrate(..., n_states=3) /
    auto_calibration.state_thresholds.auto_calibrate_states_off_idle_load
    for how off/idle/load are separated for this machine.
"""

from __future__ import annotations

import pandas as pd


def _load_single(src) -> pd.DataFrame:
    df = pd.read_excel(src, engine="openpyxl", sheet_name=0)
    df.columns = [c.strip() for c in df.columns]

    rename = {}
    for col in df.columns:
        cl = col.lower().replace(" ", "")
        if cl == "time":
            rename[col] = "timestamp_str"
        elif cl == "i_a":
            rename[col] = "i_avg_src"
        elif cl == "v":
            rename[col] = "voltage"
        elif cl == "p_w":
            rename[col] = "power"
        elif cl == "f_hz":
            rename[col] = "frequency"
    df = df.rename(columns=rename)

    df["timestamp"] = pd.to_datetime(df["timestamp_str"], errors="coerce")
    df["timestamp_str"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    df["i_avg"] = pd.to_numeric(df["i_avg_src"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["voltage"] = pd.to_numeric(df.get("voltage"), errors="coerce").fillna(0.0)
    df["power"] = pd.to_numeric(df.get("power"), errors="coerce").fillna(0.0)
    df["frequency"] = pd.to_numeric(df.get("frequency"), errors="coerce").fillna(0.0)

    return df


def load_data(source) -> pd.DataFrame:
    """
    Load the induction-motor dataset from a single Excel source, return a
    clean, chronologically-sorted DataFrame.

    Parameters
    ----------
    source : str | Path | file-like
        Path to InductionMotorDataset.xlsx (or an equivalent file-like
        object).

    Returns
    -------
    DataFrame with columns: timestamp, timestamp_str, i_avg, voltage,
    power, frequency
    """
    df = _load_single(source)
    df = df.sort_values("timestamp").reset_index(drop=True)
    cols = ["timestamp", "timestamp_str", "i_avg", "voltage", "power", "frequency"]
    return df[[c for c in cols if c in df.columns]]


def get_sample_rate(df: pd.DataFrame) -> float:
    """Estimate sampling rate in Hz from median timestamp difference."""
    if len(df) < 2:
        return 1.0
    diffs = df["timestamp"].diff().dropna().dt.total_seconds()
    median_dt = diffs.median()
    return 1.0 / median_dt if median_dt > 0 else 1.0
