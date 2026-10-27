"""
auto_calibration/calibrate.py
The single onboarding step for a brand-new machine: feed it a short
baseline recording, get back everything the rest of the pipeline needs
(window size + operating-state thresholds) -- no human-entered numbers.

    config = auto_calibrate(baseline_signal, sample_rate)
    # config["window_size_sec"], config["states"]["thresholds"], ...
    # -> save `config` once per machine; every later file from that same
    #    machine reuses it instead of recalibrating.

This is intentionally just a thin composition of the two independent
pieces already built and validated on their own:
  - auto_calibration.window_size.auto_window_size   (what should "one
    reading" span in time?)
  - auto_calibration.state_thresholds.auto_calibrate_states (given
    readings at that timescale, what operating states exist?)

Windowing has to happen first: state detection clusters per-WINDOW RMS
values, not raw samples, because raw samples are too noisy to cluster
meaningfully (same reasoning as in window_size.py's module docstring).
"""

from __future__ import annotations

import numpy as np

from .state_thresholds import auto_calibrate_states
from .window_size import auto_window_size


def _window_rms(signal: np.ndarray, sample_rate: float, window_size_sec: float) -> np.ndarray:
    """
    Minimal, dependency-free windowing: non-overlapping chunks of
    `window_size_sec`, RMS of each. Deliberately not the full Window/
    overlap machinery each per-machine package has -- calibration only
    needs one RMS number per chunk, not the chunk's data itself.
    """
    chunk_len = max(1, int(round(window_size_sec * sample_rate)))
    n_chunks = len(signal) // chunk_len
    if n_chunks < 1:
        return np.array([])
    trimmed = signal[: n_chunks * chunk_len].reshape(n_chunks, chunk_len)
    return np.sqrt(np.mean(trimmed**2, axis=1))


def auto_calibrate(
    signal: np.ndarray,
    sample_rate: float,
    n_states: int = 4,
) -> dict:
    """
    Run the full zero-configuration calibration pass for one machine.

    Parameters
    ----------
    signal      : 1-D array of a representative current channel (e.g.
                 i_avg) from a short baseline recording covering the
                 machine's normal range of operation (idle through peak).
    sample_rate : samples per second.
    n_states    : how many operating states to look for (default 4, for
                 the OFF/IDLE/NORMAL/PEAK convention used elsewhere in this
                 project).

    Returns
    -------
    dict with:
      window_size_sec  : recommended window size, seconds
      window_size_info : full diagnostics from auto_window_size
      states            : full result dict from auto_calibrate_states
      n_windows         : how many windows the baseline recording produced
                         at the recommended window size (useful to flag a
                         baseline recording that was too short)
    """
    signal = np.asarray(signal, dtype=np.float64)
    signal = signal[np.isfinite(signal)]

    window_info = auto_window_size(signal, sample_rate)
    window_size_sec = window_info["window_size_sec"]

    window_rms = _window_rms(signal, sample_rate, window_size_sec)
    states = auto_calibrate_states(window_rms, n_states=n_states)

    return {
        "window_size_sec": window_size_sec,
        "window_size_info": window_info,
        "states": states,
        "n_windows": len(window_rms),
    }
