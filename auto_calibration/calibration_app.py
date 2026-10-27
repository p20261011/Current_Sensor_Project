"""
auto_calibration/calibration_app.py
The operator-facing confirmation screen for one-time machine calibration.

Flow: pick a machine's baseline recording -> run auto_calibrate() -> show
what was found (window sizes, discovered states, a chart to eyeball) ->
let the operator rename/confirm the states -> save as that machine's
locked-in config.

Standalone Streamlit app for now (run with `streamlit run
auto_calibration/calibration_app.py`) -- not wired into the main app.py or
the mobile app yet, by design, so this piece can be tested/iterated on in
isolation first.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auto_calibration.calibrate import auto_calibrate
from auto_calibration.persistence import list_calibrated_machines, load_calibration, save_calibration

st.set_page_config(page_title="Machine Calibration", layout="wide")
st.title("Machine Calibration")
st.caption(
    "Run this once per machine, on a short recording that covers its normal "
    "range of operation (idle through peak). It figures out the machine's "
    "operating states on its own -- you just confirm/rename them."
)

# ── Known test machines (for trying this against real project data) ───────
PRESETS = {
    "Milling": ("data/milling_machine", "milling"),
    "Robo": ("data/robo/selec_em4m_datalog_robo_20260416.csv", "robo"),
    "MV Conveyer (Cyclic Run)": ("data/mv_conveyor_updated_data/Cyclic_Run_MV_Conveyer.csv", "mv_conveyer_cyclic"),
    "MV Conveyer (Stop and Run)": ("data/mv_conveyor_updated_data/Stop_and_Run_MV_Conveyer.csv", "mv_conveyer_stoprun"),
    "Wave Soldering": ("data/Current Data Final - Soldering Furnace - Sheet1.csv", "wave_soldering"),
}

source_mode = st.radio("Data source", ["Pick a known test machine", "Upload a CSV"], horizontal=True)

signal = None
sample_rate = None
default_machine_id = ""

if source_mode == "Pick a known test machine":
    choice = st.selectbox("Machine", list(PRESETS.keys()))
    path, default_machine_id = PRESETS[choice]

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
        col = st.selectbox("Which column is the current reading to calibrate on?", numeric_cols)
        sample_rate = st.number_input("Sample rate (Hz)", min_value=0.001, value=1.0, format="%.4f")
        signal = raw[col].to_numpy()
        default_machine_id = Path(uploaded.name).stem

# Streamlit only honours `value=` the first time a widget is created -- on
# later reruns it keeps whatever the user (or a previous preset) left in
# session_state, and `value=` is silently ignored. Without this guard,
# switching the preset dropdown from e.g. Robo to Milling would leave the
# text box still showing "robo" while Milling's signal was loaded, so
# clicking Save would overwrite robo.json's data into milling.json's file --
# exactly what happened here. Forcing session_state to track the preset
# keeps the box in sync whenever the underlying signal actually changes.
if st.session_state.get("_machine_id_source") != default_machine_id:
    st.session_state["machine_id_input"] = default_machine_id
    st.session_state["_machine_id_source"] = default_machine_id
machine_id = st.text_input("Machine ID (used as the saved filename)", key="machine_id_input")

if signal is not None and st.button("Run calibration", type="primary"):
    with st.spinner("Analysing baseline recording..."):
        cfg = auto_calibrate(signal, sample_rate=sample_rate)
    st.session_state["calibration"] = cfg
    st.session_state["calibration_signal"] = signal
    st.session_state["calibration_sample_rate"] = sample_rate

# ── Results + confirmation ─────────────────────────────────────────────────
if "calibration" in st.session_state:
    cfg = st.session_state["calibration"]
    sig = st.session_state["calibration_signal"]
    rate = st.session_state["calibration_sample_rate"]
    states = cfg["states"]

    with st.expander("Technical details", expanded=False):
        st.write(
            f"Cycle window: **{cfg['window_size_sec']:.4f}s** "
            f"({cfg['window_size_info']['method']})"
        )
        st.write(
            f"State window: **{cfg['state_window_size_sec']:.4f}s** "
            f"({cfg['state_window_size_info']['method']})"
        )
        st.write(f"Windows analysed: {cfg['n_windows']}")

    if not states["cluster_means"]:
        st.error("Not enough data in this recording to calibrate anything useful. Try a longer baseline recording.")
    else:
        n = states["n_states_used"]
        total_weight = sum(states["cluster_weights"]) or 1.0

        # Histogram of state-window values, with cluster boundaries overlaid,
        # so the operator can SEE whether the split looks real.
        from auto_calibration.calibrate import _window_rms
        window_vals = _window_rms(np.asarray(sig, dtype=np.float64), rate, cfg["state_window_size_sec"])

        if not states["well_separated"]:
            global_min = float(window_vals.min())
            global_max = float(window_vals.max())
            lowest_mean = states["cluster_means"][0]
            off_gap_fraction = (lowest_mean - global_min) / max(global_max - global_min, 1e-9)
            worst_sep = min(states["separation_scores"]) if states["separation_scores"] else 0.0

            if off_gap_fraction > 0.3:
                st.error(
                    f"No reliable off/idle state found in this recording. The signal ranged "
                    f"{global_min:.2f}A to {global_max:.2f}A, but the best candidate 'off' level "
                    f"({lowest_mean:.2f}A) is nowhere near the recording's own minimum -- separation "
                    f"score {worst_sep:.2f}, need at least 1.0 to trust a split. This almost always "
                    f"means the machine never actually powered off during this baseline recording "
                    f"(most likely it was left running continuously the whole time). **Don't trust "
                    f"the numbers below as real states.** Either record a longer baseline that "
                    f"includes a genuine off period, or confirm this machine runs continuously and "
                    f"treat it as a single always-on state."
                )
            else:
                st.warning(
                    "This machine's states aren't all cleanly separated -- some of the "
                    "boundaries below are low-confidence (the system is being honest "
                    "about it, not forcing a clean answer that isn't really there)."
                )

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=window_vals, nbinsx=60, name="readings"))
        for t in states["thresholds"]:
            fig.add_vline(x=t, line_dash="dash", line_color="red")
        fig.update_layout(
            title="Distribution of readings, with discovered state boundaries (red dashed lines)",
            xaxis_title="Current (A)",
            yaxis_title="Count",
            height=350,
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader(f"Discovered {n} state(s) -- confirm or rename")
        name_inputs = []
        cols = st.columns(n)
        for i in range(n):
            with cols[i]:
                pct = 100 * states["cluster_weights"][i] / total_weight
                st.metric(
                    label=f"State {i}",
                    value=f"{states['cluster_means'][i]:.3f} A",
                    delta=f"{pct:.1f}% of time",
                    delta_color="off",
                )
                default_name = states["labels"][i] if i < len(states["labels"]) else f"state_{i}"
                name = st.text_input(f"Name for state {i}", value=default_name, key=f"name_{i}")
                name_inputs.append(name)

        if st.button("Confirm and save this calibration", type="primary"):
            if not machine_id.strip():
                st.error("Please enter a machine ID before saving.")
            else:
                cfg["states"]["labels"] = name_inputs
                path = save_calibration(machine_id.strip(), cfg)
                st.success(f"Saved calibration for '{machine_id}' to {path}")

st.divider()
existing = list_calibrated_machines()
if existing:
    st.caption(f"Already-calibrated machines: {', '.join(existing)}")
