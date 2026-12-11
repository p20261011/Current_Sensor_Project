"""
mobile_api/main.py
FastAPI backend for the Flutter mobile app's live-state view.

Wraps the same auto_calibration/* modules the live_state_app.py Streamlit
app uses, decoupled from Streamlit, so the web confirmation UI and the
mobile app share one source of truth for calibration + classification
instead of two separate implementations.

Scope (per the "phone shows live state only" product decision): calibration
itself stays a one-time web/admin task done via
auto_calibration/calibration_app.py. This API only serves already-saved
calibrations. Two ways to feed it readings:
  - REPLAY (/api/machines/...): walks a machine's own saved baseline
    recording through its calibration -- the same thing live_state_app.py
    does, just over HTTP instead of in-process.
  - LIVE (/api/live/...): a real sensor (e.g. an ESP32 + CT clamp on a
    physical bulb circuit) POSTs one reading at a time as it happens; this
    API classifies each reading through the SAME saved calibration via a
    persistent DebouncedClassifier, so flipping the real switch on/off
    shows up as a live state change in the app.

Run:
    .venv/bin/uvicorn mobile_api.main:app --reload --host 0.0.0.0 --port 8000

Then, from a phone on the same Wi-Fi network as this machine, the app can
reach it at http://<this-machine's-LAN-IP>:8000 (an Android emulator on the
same machine uses http://10.0.2.2:8000 instead of localhost). A live sensor
(e.g. an ESP32) is a separate physical device on the network and must use
that same LAN IP too -- 10.0.2.2 only means anything to the emulator.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from auto_calibration.calibrate import _window_rms
from auto_calibration.live_classifier import DebouncedClassifier, default_debounce_sec
from auto_calibration.ml_classifier import classify_signal_ml, load_or_train_holdout_model
from auto_calibration.persistence import list_calibrated_machines, load_calibration
from auto_calibration.presets import MACHINE_PRESETS, load_signal_with_timestamps

app = FastAPI(title="Current Sensor Mobile API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keyed by machine_id -> {"cfg": calibration dict, "window_vals": np.ndarray,
# "results": list[dict]}. Computed once per machine on first request and
# kept for the life of the process, same pattern the old single-machine
# _cache used.
_machine_cache: dict[str, dict] = {}


def _debounce_sec(cfg: dict) -> float:
    """
    A machine's calibration can carry an explicit "debounce_sec_override"
    (set manually during onboarding, e.g. cnc_machine's 0.0) for the rare
    case where the generic rule in default_debounce_sec() doesn't fit --
    confirmed necessary on cnc_machine, whose "peak" state is always a
    single brief reading (never more than ~32 min) while the generic rule
    requires ~2.7 hours of persistence, which would make "peak" unreachable
    in the live view. Every other machine has no override key and falls
    through to the same default_debounce_sec() behavior as before.
    """
    override = cfg.get("debounce_sec_override")
    if override is not None:
        return float(override)
    return default_debounce_sec(cfg)


def _off_gap_warning(cfg: dict, window_vals: np.ndarray) -> str | None:
    """
    Same honesty check calibration_app.py shows on the web: when the states
    aren't well separated, is the "off" cluster at least near the
    recording's real minimum (a borderline split) or nowhere close to it (a
    sign the machine was never actually off during the baseline)?
    """
    states = cfg["states"]
    if states["well_separated"]:
        return None

    global_min = float(window_vals.min())
    global_max = float(window_vals.max())
    lowest_mean = states["cluster_means"][0]
    off_gap_fraction = (lowest_mean - global_min) / max(global_max - global_min, 1e-9)
    worst_sep = min(states["separation_scores"]) if states["separation_scores"] else 0.0

    if off_gap_fraction > 0.3:
        return (
            f"No reliable off/idle state found in this recording. The signal ranged "
            f"{global_min:.2f}A to {global_max:.2f}A, but the best candidate 'off' level "
            f"({lowest_mean:.2f}A) is nowhere near the recording's own minimum -- separation "
            f"score {worst_sep:.2f}, need at least 1.0 to trust a split. This almost always "
            f"means the machine never actually powered off during this baseline recording. "
            f"Don't trust these states as real -- record a longer baseline that includes a "
            f"genuine off period, or treat this machine as a single always-on state."
        )
    return (
        "This machine's states aren't all cleanly separated -- some boundaries are "
        "low-confidence (being honest about it, not forcing a clean answer that isn't "
        "really there)."
    )


def _ensure_machine(machine_id: str) -> dict:
    if machine_id in _machine_cache:
        return _machine_cache[machine_id]

    if machine_id not in list_calibrated_machines():
        raise HTTPException(status_code=404, detail=f"'{machine_id}' has not been calibrated yet.")
    if machine_id not in MACHINE_PRESETS:
        raise HTTPException(status_code=404, detail=f"No recording source known for '{machine_id}'.")

    cfg = load_calibration(machine_id)
    signal, sample_rate, timestamps = load_signal_with_timestamps(machine_id)
    signal = np.asarray(signal, dtype=np.float64)
    state_window_size_sec = cfg["state_window_size_sec"]
    window_vals = _window_rms(signal, sample_rate, state_window_size_sec)

    # Same chunking _window_rms uses internally, applied to the timestamps
    # instead of the signal, so window i's timestamp lines up exactly with
    # results[i] -- each window's timestamp is its chunk's first raw sample.
    chunk_len = max(1, int(round(state_window_size_sec * sample_rate)))
    n_chunks = len(window_vals)
    window_timestamps = timestamps[: n_chunks * chunk_len : chunk_len][:n_chunks]

    if cfg["states"].get("method") == "ml_gradient_boosted":
        # This machine's states aren't a per-machine fit at all -- they
        # come from a model trained only on OTHER machine types (see
        # auto_calibration/ml_classifier.py). No debounce: cfg's
        # debounce_sec_override is 0.0 for this method.
        model = load_or_train_holdout_model(cfg["states"]["held_out_machine_type"])
        results = classify_signal_ml(window_vals, model)
    else:
        debouncer = DebouncedClassifier(cfg, debounce_sec=_debounce_sec(cfg))
        results = [debouncer.update(v) for v in window_vals]

    labels = cfg["states"]["labels"]
    counts = [0] * len(labels)
    daily_breakdown: dict[str, dict[str, float]] = {}
    for r, ts in zip(results, window_timestamps):
        idx = r["state_index"]
        if idx is None or not (0 <= idx < len(counts)):
            continue
        counts[idx] += 1
        label = labels[idx]
        date_str = str(ts)[:10]
        day = daily_breakdown.setdefault(date_str, {lbl: 0.0 for lbl in labels})
        day[label] += state_window_size_sec
    state_durations_sec = {label: count * state_window_size_sec for label, count in zip(labels, counts)}

    last = results[-1] if results else None

    entry = {
        "cfg": cfg,
        "window_vals": window_vals,
        "results": results,
        "state_durations_sec": state_durations_sec,
        "daily_breakdown": dict(sorted(daily_breakdown.items())),
        "current_state": last["state"] if last else None,
        "current_state_index": last["state_index"] if last else None,
        "current_value": last["value"] if last else None,
    }
    _machine_cache[machine_id] = entry
    return entry


@app.get("/api/machines")
def list_machines():
    out = []
    for machine_id in list_calibrated_machines():
        if machine_id not in MACHINE_PRESETS:
            continue
        entry = _ensure_machine(machine_id)
        cfg = entry["cfg"]
        out.append(
            {
                "id": machine_id,
                "label": MACHINE_PRESETS[machine_id]["label"],
                "labels": cfg["states"]["labels"],
                "well_separated": cfg["states"]["well_separated"],
                "warning": _off_gap_warning(cfg, entry["window_vals"]),
                "current_state": entry["current_state"],
                "current_state_index": entry["current_state_index"],
                "current_value": entry["current_value"],
                "state_durations_sec": entry["state_durations_sec"],
            }
        )
    return out


@app.get("/api/daily_summary")
def daily_summary():
    """
    Every calibrated machine's time-in-state broken down by calendar day,
    for the dashboard's combined cross-machine Daily Summary page. Most
    recordings only span one real day; Milling (6 days) and Wave Soldering
    (3 days) are the ones where this is actually interesting.
    """
    out = []
    for machine_id in list_calibrated_machines():
        if machine_id not in MACHINE_PRESETS:
            continue
        entry = _ensure_machine(machine_id)
        cfg = entry["cfg"]
        days = [
            {"date": date_str, "state_durations_sec": durations}
            for date_str, durations in entry["daily_breakdown"].items()
        ]
        out.append(
            {
                "id": machine_id,
                "label": MACHINE_PRESETS[machine_id]["label"],
                "labels": cfg["states"]["labels"],
                "days": days,
            }
        )
    return out


@app.get("/api/machines/{machine_id}/live_state")
def live_state(machine_id: str, center: int = 0, radius: int = 300):
    entry = _ensure_machine(machine_id)
    cfg = entry["cfg"]
    results = entry["results"]
    total = len(results)

    if total == 0:
        raise HTTPException(status_code=422, detail="This recording is too short to produce even one state window.")

    center = max(0, min(center, total - 1))
    lo = max(0, center - radius)
    hi = min(total, center + radius + 1)

    points = [
        {
            "index": i,
            "value": r["value"],
            "state": r["state"],
            "state_index": r["state_index"],
            "confidence": r["confidence"],
            "is_anomaly": r["is_anomaly"],
        }
        for i, r in enumerate(results[lo:hi], start=lo)
    ]

    return {
        "total_windows": total,
        "state_window_size_sec": cfg["state_window_size_sec"],
        "debounce_sec": _debounce_sec(cfg),
        "labels": cfg["states"]["labels"],
        "well_separated": cfg["states"]["well_separated"],
        "warning": _off_gap_warning(cfg, entry["window_vals"]),
        "state_durations_sec": entry["state_durations_sec"],
        "points": points,
    }


# ─── LIVE ingestion (real sensor, one reading at a time) ────────────────────
#
# A live session reuses a machine's EXISTING saved calibration (it does not
# relearn thresholds from the live stream -- that would need its own
# baseline recording and confirmation step, same as any other machine). It
# just classifies each incoming reading through the same DebouncedClassifier
# machinery as the replay endpoints, kept alive across requests so debounce
# state (and running state-duration totals) persist for the whole session.

_LIVE_HISTORY_MAXLEN = 3600  # ~1 hour at 1 reading/sec


class _LiveSession:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.classifier = DebouncedClassifier(cfg, debounce_sec=_debounce_sec(cfg))
        self.history: deque = deque(maxlen=_LIVE_HISTORY_MAXLEN)
        self.state_durations_sec: dict[str, float] = {label: 0.0 for label in cfg["states"]["labels"]}
        self.last_ts: float | None = None
        self.last_label: str | None = None
        self.next_index = 0


_live_sessions: dict[str, _LiveSession] = {}


class LiveReading(BaseModel):
    value: float


def _live_cfg(machine_id: str) -> dict:
    if machine_id not in list_calibrated_machines():
        raise HTTPException(status_code=404, detail=f"'{machine_id}' has not been calibrated yet.")
    return load_calibration(machine_id)


def _get_live_session(machine_id: str) -> _LiveSession:
    session = _live_sessions.get(machine_id)
    if session is None:
        session = _LiveSession(_live_cfg(machine_id))
        _live_sessions[machine_id] = session
    return session


@app.post("/api/live/{machine_id}/ingest")
def live_ingest(machine_id: str, reading: LiveReading):
    """
    Called by the sensor (e.g. an ESP32) once per reading. Classifies the
    value against the machine's saved calibration and returns the
    (debounced) confirmed state for that reading.
    """
    session = _get_live_session(machine_id)
    now = time.time()

    if session.last_ts is not None and session.last_label is not None:
        elapsed = max(0.0, now - session.last_ts)
        session.state_durations_sec[session.last_label] = (
            session.state_durations_sec.get(session.last_label, 0.0) + elapsed
        )

    result = session.classifier.update(reading.value)
    point = {
        "index": session.next_index,
        "timestamp": now,
        "value": result["value"],
        "state": result["state"],
        "state_index": result["state_index"],
        "confidence": result["confidence"],
        "is_anomaly": result["is_anomaly"],
    }
    session.history.append(point)
    session.next_index += 1
    session.last_ts = now
    session.last_label = result["state"]

    return point


@app.post("/api/live/{machine_id}/reset")
def live_reset(machine_id: str):
    """Start a fresh live session: clears history, duration totals, and debounce state."""
    _live_sessions[machine_id] = _LiveSession(_live_cfg(machine_id))
    return {"status": "reset"}


@app.get("/api/live/{machine_id}/tail")
def live_tail(machine_id: str, n: int = 300):
    """Polled by the app: the most recent `n` live readings plus running totals."""
    session = _get_live_session(machine_id)
    points = list(session.history)[-n:]
    return {
        "labels": session.cfg["states"]["labels"],
        "well_separated": session.cfg["states"]["well_separated"],
        "current_state": session.last_label,
        "has_readings": session.last_ts is not None,
        "state_durations_sec": session.state_durations_sec,
        "points": points,
    }
