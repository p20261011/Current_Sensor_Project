"""
current_transformer/data_loader.py
Load and preprocess the "current transformer" dataset from the new hardware
setup (CurrentTransformerDataset.xlsx) -- a CT clamp logging a real load
(with Voltage/Power/PF/Frequency/Energy alongside it).

Key facts about the source data:
  - A single Excel sheet with columns: time, V, I_A, Isec_mA, P_W, S_VA,
    Q_VAR, PF, F_Hz, E_kWh.
  - Rows are already logged chronologically (ascending) with proper
    "YYYY-MM-DD HH:MM:SS" timestamps -- no reversal or re-spacing needed,
    unlike the bulb dataset. Some consecutive rows share the same second
    (sub-second polling), which is fine: the median gap is still ~1s.
  - I_A (the clamp's primary-side current reading, in Amps) is kept as the
    i_avg-equivalent classification channel, consistent with every other
    machine in this project. It reads 0.0 A while the load is off and a
    nonzero load current otherwise (the recording shows several real load
    levels, e.g. ~4.4A / ~6.8A / ~10A, since the connected load's draw
    varied during the recording -- auto_calibrate() groups all of that
    into a single "on" state against the "off" 0.0A baseline, same 2-state
    off/on policy used for every other machine).
  - Near the very end of the recording the meter also reports V = 0 and
    F_Hz = 0 alongside I_A = 0 (it stops reporting line reference once
    there's no current at all) -- harmless for calibration since only I_A
    is used, but V/F are coerced to NaN-safe numerics regardless.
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
    Load the current-transformer dataset from a single Excel source, return
    a clean, chronologically-sorted DataFrame.

    Parameters
    ----------
    source : str | Path | file-like
        Path to CurrentTransformerDataset.xlsx (or an equivalent file-like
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
