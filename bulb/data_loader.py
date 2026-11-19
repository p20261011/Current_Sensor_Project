"""
bulb/data_loader.py
Load and preprocess the "simple bulb circuit" dataset from the new hardware
setup (BulbDataset.ods).

Key facts about the source data:
  - A single ODS sheet with columns: Time, Voltage (V), Current (A),
    Power (W), Apparent (VA), Reactive (var), PF, Frequency (Hz), Energy (Wh)
  - Rows are logged NEWEST-FIRST (descending time) -- must be reversed to
    get chronological order.
  - Time is a bare "H:MM:SS AM/PM" string with no date and only 1-second
    resolution, so many consecutive rows share the exact same timestamp
    (the logger polls faster than it timestamps). Using those raw
    timestamps directly would give a sample-rate estimate of "infinity"
    (zero median diff). Instead we keep the real total duration (first
    reading to last reading) but re-space the samples evenly across it --
    same number of samples, same total duration, no zero/duplicate gaps.
  - Current (A) is the i_avg-equivalent channel the rest of auto_calibration
    expects: ~0.16-0.4 A while the bulb is off (sensor noise floor, no real
    current flowing) and ~0.32-0.62 A while it's genuinely on and drawing
    mains current -- Voltage/Power separate the two states more cleanly,
    but Current is kept as the classification channel for consistency with
    every other machine in this project.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _load_single(src) -> pd.DataFrame:
    df = pd.read_excel(src, engine="odf", sheet_name=0)
    df.columns = [c.strip() for c in df.columns]

    rename = {}
    for col in df.columns:
        cl = col.lower().replace(" ", "").replace("(a)", "").replace("(v)", "").replace("(w)", "")
        if cl == "time":
            rename[col] = "timestamp_str"
        elif cl == "current":
            rename[col] = "i_avg_src"
        elif cl == "voltage":
            rename[col] = "voltage"
        elif cl == "power":
            rename[col] = "power"
        elif cl.startswith("frequency"):
            rename[col] = "frequency"
    df = df.rename(columns=rename)

    # ── Reverse: source rows are newest-first ──────────────────────────
    df = df.iloc[::-1].reset_index(drop=True)

    # ── Numeric conversion ─────────────────────────────────────────────
    df["i_avg"] = pd.to_numeric(df["i_avg_src"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "voltage" in df.columns:
        df["voltage"] = pd.to_numeric(df["voltage"], errors="coerce").fillna(0.0)
    if "power" in df.columns:
        df["power"] = pd.to_numeric(df["power"], errors="coerce").fillna(0.0)
    if "frequency" in df.columns:
        df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce").fillna(50.0)
    else:
        df["frequency"] = 50.0

    # ── Parse the bare "H:MM:SS AM/PM" time, then re-space evenly ──────
    parsed = pd.to_datetime(df["timestamp_str"], format="%I:%M:%S %p", errors="coerce")
    base = parsed.dropna().iloc[0]
    n = len(df)
    if n >= 2 and parsed.notna().all():
        # Walk-clock duration from first to last reading, allowing for a
        # possible midnight wrap (logger ran past 12:00:00 AM/PM).
        raw_elapsed = (parsed - base).dt.total_seconds().to_numpy()
        for i in range(1, n):
            if raw_elapsed[i] < raw_elapsed[i - 1]:
                raw_elapsed[i:] += 12 * 3600
        total_duration_sec = float(raw_elapsed[-1])
    else:
        total_duration_sec = float(n - 1)

    if total_duration_sec <= 0:
        total_duration_sec = float(max(n - 1, 1))

    even_offsets = np.linspace(0.0, total_duration_sec, n)
    df["timestamp"] = [base + pd.Timedelta(seconds=float(s)) for s in even_offsets]

    return df


def load_data(source) -> pd.DataFrame:
    """
    Load the bulb dataset from a single ODS source, return a clean,
    chronologically-sorted DataFrame.

    Parameters
    ----------
    source : str | Path | file-like
        Path to BulbDataset.ods (or an equivalent file-like object).

    Returns
    -------
    DataFrame with columns: timestamp, timestamp_str, i_avg, voltage,
    power, frequency
    """
    df = _load_single(source)
    cols = ["timestamp", "timestamp_str", "i_avg", "voltage", "power", "frequency"]
    return df[[c for c in cols if c in df.columns]]


def get_sample_rate(df: pd.DataFrame) -> float:
    """Estimate sampling rate in Hz from median timestamp difference."""
    if len(df) < 2:
        return 1.0
    diffs = df["timestamp"].diff().dropna().dt.total_seconds()
    median_dt = diffs.median()
    return 1.0 / median_dt if median_dt > 0 else 1.0
