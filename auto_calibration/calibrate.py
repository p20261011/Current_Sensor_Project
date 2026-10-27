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

IMPORTANT: this needs TWO DIFFERENT window sizes, not one, found the hard
way on real Conveyer/Robo data. auto_window_size()'s default answer is
tuned to span one full work CYCLE (useful for FFT/periodicity analysis) --
but a cycle is usually made of several distinct sub-phases (e.g. a
conveyor's stopped -> start-inrush -> running -> stop-transition), so a
window that long BLENDS those phases together into one blurry average
instead of isolating them. Verified empirically: clustering Conveyer's
cyclic-run data with 30s windows (the detected cycle length) found 4
nearly-identical clusters (0.509-0.54A, a fake, blended split); clustering
with ~1s windows (the finest reliable grain) found the REAL 4 phases
(0.286A stopped / 0.458A stop-transition / 0.584A running / 0.679A
start-inrush) with much stronger separation. Robo showed the same pattern
(well_separated flipped from False to True once given the finer window).

So state clustering here deliberately asks auto_window_size() for its
FALLBACK-tier answer with k_periods=1 and no artificial 5-sample floor
(min_window_samples=1.0) -- the shortest window that's still one
decorrelation-grain long, not "one full cycle." Windowing still happens
before clustering (raw samples are noisier than a quick 1-grain average),
just at a much finer grain than the cycle-level window used elsewhere.
"""

from __future__ import annotations

import numpy as np

from .state_thresholds import auto_calibrate_states_adaptive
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
    max_states: int = 4,
) -> dict:
    """
    Run the full zero-configuration calibration pass for one machine.

    Parameters
    ----------
    signal      : 1-D array of a representative current channel (e.g.
                 i_avg) from a short baseline recording covering the
                 machine's normal range of operation (idle through peak).
    sample_rate : samples per second.
    max_states  : the MOST states to look for (4, for the OFF/IDLE/NORMAL/
                 PEAK convention used elsewhere in this project) -- NOT a
                 fixed count. The actual number used is found by trying
                 max_states, max_states-1, ... down to 2, and keeping the
                 largest count where every state is genuinely separated.
                 This matters: forcing a fixed count breaks on machines
                 like Milling, whose "running" range is a continuum rather
                 than discrete tiers -- it only has 2 real states (off,
                 on), and forcing 4 manufactures a fake split (verified:
                 two forced clusters landed at 3.32A/3.346A, essentially on
                 top of each other). See state_thresholds.
                 auto_calibrate_states_adaptive for the search itself.

    Returns
    -------
    dict with:
      window_size_sec        : recommended CYCLE window size, seconds --
                               for FFT/periodicity-style feature extraction
                               (one window should span one full work cycle
                               when the machine has one).
      window_size_info       : full diagnostics from auto_window_size for
                               the cycle window.
      state_window_size_sec  : recommended STATE-CLASSIFICATION window,
                               seconds -- deliberately much finer-grained,
                               so each window sits inside a single
                               operating phase instead of blending several
                               together (see module docstring).
      state_window_size_info : full diagnostics from auto_window_size for
                               the state window.
      states                 : full result dict from auto_calibrate_states,
                               computed on state-window-sized chunks.
      n_windows               : how many state windows the baseline
                               recording produced (useful to flag a
                               baseline recording that was too short).
    """
    signal = np.asarray(signal, dtype=np.float64)
    signal = signal[np.isfinite(signal)]

    window_info = auto_window_size(signal, sample_rate)
    window_size_sec = window_info["window_size_sec"]

    state_window_info = auto_window_size(
        signal,
        sample_rate,
        use_periodicity=False,
        k_periods=1.0,
        min_window_samples=1.0,
    )
    state_window_size_sec = state_window_info["window_size_sec"]

    window_rms = _window_rms(signal, sample_rate, state_window_size_sec)
    states = auto_calibrate_states_adaptive(window_rms, max_states=max_states)

    return {
        "window_size_sec": window_size_sec,
        "window_size_info": window_info,
        "state_window_size_sec": state_window_size_sec,
        "state_window_size_info": state_window_info,
        "states": states,
        "n_windows": len(window_rms),
    }
