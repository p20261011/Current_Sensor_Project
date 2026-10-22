"""
mobile_api/main.py
Lightweight FastAPI backend for the Flutter mobile app.

Wraps the same milling/* modules app.py already uses, decoupled from
Streamlit, so the Streamlit dashboard and the mobile app share one source
of truth for data processing instead of two separate implementations.

Scope for this first version (deliberately minimal, matches the "basic app,
static data is fine for now" MVP):
  - One machine (Milling Machine).
  - Default thresholds / default window size only — no per-request threshold
    overrides yet (that can be added the same way app.py's sidebar does it,
    once the app needs it).
  - Results are computed once and cached in memory for the life of the
    process, not recomputed per request.

Run:
    .venv/bin/uvicorn mobile_api.main:app --reload --host 0.0.0.0 --port 8000

Then, from a phone on the same Wi-Fi network as this machine, the app can
reach it at http://<this-machine's-LAN-IP>:8000 (an Android emulator on the
same machine uses http://10.0.2.2:8000 instead of localhost).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from milling.data_loader import load_data, get_sample_rate
from milling.windowing import generate_windows, get_window_timestamps
from milling.fft_analysis import batch_compute_fft
from milling.validation import validate_window, validate_dataset
from milling.validation import DEFAULT_THRESHOLDS as VAL_THRESHOLDS
from milling.feature_engineering import compute_features
from milling.rag_classifier import classify
from milling.rag_classifier import DEFAULT_THRESHOLDS as RAG_THRESHOLDS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MILLING_CSV = DATA_DIR / "milling_machine" / "selec_em4m_datalog (1).csv"
WINDOW_SIZE_SEC = 20   # matches MACHINE_META["milling"]["default_ws"] in app.py
MAX_WINDOWS = 1000     # matches MAX_WINDOWS in app.py

app = FastAPI(title="Current Sensor Mobile API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cache: dict = {}


def _ensure_pipeline() -> None:
    """Run the Milling pipeline once and cache the results."""
    if _cache:
        return

    df = load_data(MILLING_CSV)
    sr = get_sample_rate(df)

    windows = generate_windows(df, window_size_sec=WINDOW_SIZE_SEC, overlap=0.5, sample_rate=sr)
    if len(windows) > MAX_WINDOWS:
        step = len(windows) // MAX_WINDOWS
        windows = windows[::step]

    fft_cache = batch_compute_fft(windows, sample_rate=sr)
    features = [compute_features(w.data, f) for w, f in zip(windows, fft_cache)]
    val_results = [validate_window(w.data, thresholds=VAL_THRESHOLDS) for w in windows]
    dataset_val = validate_dataset(windows, thresholds=VAL_THRESHOLDS)
    states = [classify(f, thresholds=RAG_THRESHOLDS).state for f in features]
    win_centres = get_window_timestamps(windows)

    _cache.update(
        df=df,
        windows=windows,
        features=features,
        val_results=val_results,
        dataset_val=dataset_val,
        states=states,
        win_centres=win_centres,
    )


@app.get("/api/machines")
def list_machines():
    return [{"id": "milling", "label": "Milling Machine"}]


@app.get("/api/milling/overview")
def milling_overview():
    _ensure_pipeline()
    states = _cache["states"]
    dataset_val = _cache["dataset_val"]

    counts: dict[str, int] = {}
    for s in states:
        counts[s] = counts.get(s, 0) + 1

    return {
        "is_dataset_valid": dataset_val.is_dataset_valid,
        "valid_pct": round(dataset_val.valid_pct, 1),
        "total_windows": len(states),
        "state_counts": counts,
        "latest_state": states[-1] if states else None,
        "latest_timestamp": str(_cache["win_centres"][-1]) if len(_cache["win_centres"]) else None,
    }


@app.get("/api/milling/timeseries")
def milling_timeseries(minutes: int = 30, skip_seconds: int = 30):
    """
    Raw I1/I2/I3/I_avg samples for the last `minutes` of the dataset.

    Drops the first `skip_seconds` of whatever window this returns, since a
    motor/spindle startup draws a brief, large inrush current that otherwise
    dominates the chart's Y-axis scale and makes the actual steady-running
    current look like a flat line by comparison.
    """
    _ensure_pipeline()
    df = _cache["df"]
    end_ts = df["timestamp"].iloc[-1]
    start_ts = end_ts - pd.Timedelta(minutes=minutes)
    view = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]

    if len(view) and skip_seconds > 0:
        trimmed_start = view["timestamp"].iloc[0] + pd.Timedelta(seconds=skip_seconds)
        view = view[view["timestamp"] >= trimmed_start]

    return [
        {
            "timestamp": row.timestamp.isoformat(),
            "i1": float(row.i1),
            "i2": float(row.i2),
            "i3": float(row.i3),
            "i_avg": float(row.i_avg),
        }
        for row in view.itertuples()
    ]


@app.get("/api/milling/states")
def milling_states():
    """
    Per-window load state (OFF/IDLE/NORMAL/PEAK) and RMS current, across the
    ENTIRE dataset (not just a recent slice) — one entry per 20s analysis
    window, ~1005 total. This is the "whole history" view: small enough to
    send in one response, unlike the 110k+ raw samples.
    """
    _ensure_pipeline()
    windows = _cache["windows"]
    features = _cache["features"]
    states = _cache["states"]
    win_centres = _cache["win_centres"]

    return [
        {
            "index": i,
            "start_time": w.start_time.isoformat(),
            "end_time": w.end_time.isoformat(),
            "centre": pd.Timestamp(c).isoformat(),
            "state": s,
            "rms_i_avg": round(float(f.rms_i_avg), 4),
        }
        for i, (w, s, c, f) in enumerate(zip(windows, states, win_centres, features))
    ]
