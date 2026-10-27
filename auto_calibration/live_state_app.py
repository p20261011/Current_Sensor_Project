"""
auto_calibration/live_state_app.py
The "what is the machine doing right now" view -- the payoff of the whole
calibration pipeline. Loads an already-calibrated machine (see
calibration_app.py) and replays a recording through the live classifier,
with play/pause/jump-to-point controls (same convention app.py already
uses for load-analysis playback), so it behaves like watching a live feed
even though it's technically replaying a file.

Standalone Streamlit app for now (run with `streamlit run
auto_calibration/live_state_app.py`) -- not wired into app.py or the
mobile app yet, by design.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auto_calibration.calibrate import _window_rms
from auto_calibration.live_classifier import DebouncedClassifier, default_debounce_sec
from auto_calibration.persistence import list_calibrated_machines, load_calibration

st.set_page_config(page_title="Live Machine State", layout="wide")
st.title("Live Machine State")

PALETTE = ["#3498db", "#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#9b59b6", "#1abc9c", "#34495e"]


def _ss(key, default=None):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _ss_set(key, value):
    st.session_state[key] = value


machines = list_calibrated_machines()
if not machines:
    st.warning(
        "No calibrated machines yet. Run `streamlit run auto_calibration/calibration_app.py` "
        "first to calibrate one."
    )
    st.stop()

machine_id = st.selectbox("Calibrated machine", machines)
cfg = load_calibration(machine_id)
states = cfg["states"]
labels = states["labels"]
n_states = states["n_states_used"]
colors = {i: PALETTE[i % len(PALETTE)] for i in range(n_states)}

PRESETS = {
    "Milling": ("data/milling_machine", "milling"),
    "Robo": ("data/robo/selec_em4m_datalog_robo_20260416.csv", "robo"),
    "MV Conveyer (Cyclic Run)": ("data/mv_conveyor_updated_data/Cyclic_Run_MV_Conveyer.csv", "mv_conveyer_cyclic"),
    "MV Conveyer (Stop and Run)": ("data/mv_conveyor_updated_data/Stop_and_Run_MV_Conveyer.csv", "mv_conveyer_stoprun"),
    "Wave Soldering": ("data/Current Data Final - Soldering Furnace - Sheet1.csv", "wave_soldering"),
}

st.caption(f"Calibrated states: {', '.join(labels)}")
source_mode = st.radio("Data to replay", ["Pick a known test machine", "Upload a CSV"], horizontal=True)

signal, sample_rate = None, None
if source_mode == "Pick a known test machine":
    choice = st.selectbox("Recording", list(PRESETS.keys()))
    path, _ = PRESETS[choice]
    if choice == "Milling":
        from milling.data_loader import load_data
        df = load_data(path)
    elif choice == "Robo":
        from robo.data_loader import load_data
        df = load_data(path)
    elif choice.startswith("MV Conveyer"):
        from mv_conveyer.data_loader import load_data
        df = load_data(path)
    else:
        from wave_soldering.data_loader import load_data
        df = load_data(path)
    signal = df["i_avg"].to_numpy()
    diffs = df["timestamp"].diff().dropna().dt.total_seconds()
    sample_rate = 1.0 / diffs.median()
else:
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        numeric_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
        col = st.selectbox("Which column is the current reading?", numeric_cols)
        sample_rate = st.number_input("Sample rate (Hz)", min_value=0.001, value=1.0, format="%.4f")
        signal = raw[col].to_numpy()

if signal is None:
    st.stop()

window_vals = _window_rms(np.asarray(signal, dtype=np.float64), sample_rate, cfg["state_window_size_sec"])
debouncer = DebouncedClassifier(cfg)
results = [debouncer.update(v) for v in window_vals]
n_windows = len(results)
st.caption(
    f"Debounce: {default_debounce_sec(cfg):.1f}s "
    f"({'no debounce -- this machine has a real fast work-cycle' if default_debounce_sec(cfg) == 0 else 'filtering out state changes shorter than this'})"
)

if n_windows == 0:
    st.error("This recording is too short to produce even one state window.")
    st.stop()

_ss("play_idx", 0)
_ss("playing", False)

ctrl1, ctrl2, ctrl3 = st.columns([1, 2, 2])
with ctrl1:
    if st.button("Reset"):
        _ss_set("play_idx", 0)
        _ss_set("playing", False)
        st.rerun()
    if st.button("Pause" if st.session_state["playing"] else "Play"):
        _ss_set("playing", not st.session_state["playing"])
        st.rerun()
with ctrl2:
    speed = st.slider("Speed (steps/sec)", 1, 50, 10)
with ctrl3:
    manual_idx = st.slider("Jump to window", 0, n_windows - 1, min(st.session_state["play_idx"], n_windows - 1))
    if manual_idx != st.session_state["play_idx"] and not st.session_state["playing"]:
        _ss_set("play_idx", manual_idx)

idx = max(0, min(st.session_state["play_idx"], n_windows - 1))
cur = results[idx]
cur_color = colors.get(cur["state_index"], "#95a5a6") if cur["state_index"] is not None else "#95a5a6"

col_state, col_detail = st.columns([1, 2])
with col_state:
    st.markdown(
        f"""
        <div style="background:{cur_color};border-radius:12px;padding:24px;text-align:center;">
            <div style="font-size:14px;color:white;opacity:0.85;">CURRENT STATE</div>
            <div style="font-size:32px;color:white;font-weight:bold;">{cur['state']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if cur["is_anomaly"]:
        st.error(f"Anomaly -- reading doesn't fit any calibrated state (z={cur['z_score']:.1f})")
with col_detail:
    st.metric("Reading", f"{cur['value']:.3f} A")
    st.metric("Window", f"{idx} / {n_windows - 1}")
    conf = cur["confidence"]
    st.metric("State confidence", f"{conf:.2f}" if conf is not None else "n/a")

# Timeline: signal value with background shaded by classified state, plus a
# marker at the current playback position.
plot_window = 300
lo = max(0, idx - plot_window)
hi = min(n_windows, idx + plot_window)
xs = list(range(lo, hi))
ys = [r["value"] for r in results[lo:hi]]

fig = go.Figure()
fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#2c3e50"), showlegend=False))
seen_labels = set()
run_start = lo
for i in range(lo, hi + 1):
    changed = i == hi or results[i]["state_index"] != results[run_start]["state_index"]
    if changed:
        si = results[run_start]["state_index"]
        label = results[run_start]["state"]
        fig.add_vrect(
            x0=run_start - 0.5, x1=i - 0.5,
            fillcolor=colors.get(si, "#95a5a6"), opacity=0.18, line_width=0,
            annotation_text=label if label not in seen_labels else None,
            annotation_position="top left",
        )
        seen_labels.add(label)
        run_start = i
fig.add_vline(x=idx, line_color="black", line_width=2)
fig.update_layout(height=350, xaxis_title="Window index", yaxis_title="Current (A)", margin=dict(t=30))
st.plotly_chart(fig, width="stretch")

if st.session_state["playing"] and idx < n_windows - 1:
    time.sleep(1.0 / speed)
    _ss_set("play_idx", idx + 1)
    st.rerun()
