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

A SECOND, separate problem turned up once hierarchical clustering could
find fine structure: a fine state window is only correct for machines that
genuinely DWELL at discrete levels (Milling/Robo/Conveyer: flat for
several seconds, then a sharp jump). Wave Soldering and the induction
motor dataset instead CONTINUOUSLY SWEEP through their whole range every
cycle, with no flat spots at all (verified on Wave Soldering's raw trace:
1.88 -> 21.93 -> 8.88 -> 3.52 -> 1.82 -> 21.97 -> ..., a smooth repeating
decay curve, never holding still). A fine window there just samples
different POINTS along one smooth ripple, which clustering then
misreports as several fake "states" -- confirmed: Wave Soldering came out
with 8 suspiciously evenly-spaced clusters (~3A apart), the signature of
slicing a smooth sweep into equal pieces, not finding real structure.

The fix: measure DWELLING FRACTION first (what fraction of consecutive
samples barely change at all -- see _dwelling_fraction). Machines that
genuinely dwell (Milling 0.97, Robo 0.72, Conveyer 0.58) keep the fine
state window as before. Machines that don't (Wave Soldering 0.12,
induction motor 0.31) get a MUCH LONGER state window instead -- several
multiples of the detected cycle length, so the ripple averages out across
many repeats and only genuine slower state changes (if any exist in the
recording) survive. Verified on Wave Soldering: smoothing over 5/10/20
cycle-lengths all consistently collapse to exactly 1 real state (~12.7A)
-- the honest answer, since this recording never actually captured a
genuine off/idle period, just continuous running with internal ripple.
"""

from __future__ import annotations

import numpy as np

from .state_thresholds import auto_calibrate_states, auto_calibrate_states_off_idle_load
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


DWELLING_THRESHOLD = 0.4
SMOOTHING_CYCLES = 10.0


def _dwelling_fraction(signal: np.ndarray, rel_threshold: float = 0.02) -> float:
    """
    What fraction of consecutive samples barely change at all (relative to
    the signal's overall range)? High = the signal holds flat at discrete
    levels between sharp jumps (a real state machine). Low = the signal is
    continuously in motion with no flat spots (e.g. a smooth repeating
    ripple/duty-cycle) -- in which case per-sample clustering would mistake
    different points along one smooth sweep for separate "states."
    """
    rng = float(signal.max() - signal.min())
    if rng <= 0:
        return 1.0
    diffs = np.abs(np.diff(signal))
    return float((diffs < rel_threshold * rng).mean())


def auto_calibrate(
    signal: np.ndarray,
    sample_rate: float,
    n_states: int = 2,
) -> dict:
    """
    Run the full zero-configuration calibration pass for one machine.

    DELIBERATELY SIMPLIFIED to just off vs. on (n_states=2) by default.
    We tried harder (hierarchical recursive splitting, hunting for 3-8
    genuine states per machine) and it DID find real structure -- but it's
    also where every single edge case in this pipeline came from: Milling's
    forced-4-states fake split, Wave Soldering's 8 fake evenly-spaced
    "states" from a smooth ripple, percentage-of-max not generalizing. The
    off/on split, in contrast, has never once failed or needed a fix across
    Milling, Robo, both Conveyer recordings, or Wave Soldering -- it's the
    one thing solid enough to build a live dashboard on with confidence.
    Finer-grained states remain available via
    state_thresholds.auto_calibrate_states_hierarchical() for a future
    "advanced" mode, but should only ever reach a user through the
    human-confirmation screen, never silently trusted the way this
    function's default output is.

    Parameters
    ----------
    signal      : 1-D array of a representative current channel (e.g.
                 i_avg) from a short baseline recording covering the
                 machine's normal range of operation (idle through peak).
    sample_rate : samples per second.
    n_states    : how many states to resolve. Defaults to 2 (off/on) for
                 the reasons above; pass more only for exploratory/advanced
                 use, with the same scrutiny the hierarchical function's
                 docstring describes. n_states=3 is a special case, NOT a
                 flat 3-component GMM: it calls
                 auto_calibrate_states_off_idle_load, which isolates OFF as
                 a hard current floor first (same fix _zero_floor_split
                 applies for n_states=2) and only clusters the remaining
                 "running" values into idle/load -- for machines (e.g. an
                 induction motor, a load-bank test rig) whose off state is
                 a true zero but whose "on" time itself has two genuinely
                 different levels.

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
    fine_state_window_sec = state_window_info["window_size_sec"]

    dwelling_fraction = _dwelling_fraction(signal)
    if dwelling_fraction < DWELLING_THRESHOLD:
        # Continuously sweeping, no real dwelling -- a fine window would
        # just sample different points along one smooth ripple. Smooth over
        # several multiples of the cycle length instead, so the ripple
        # averages out and only genuine slower state changes remain.
        if window_info["method"] == "dominant_cycle":
            state_window_size_sec = max(fine_state_window_sec, window_info["period_sec"] * SMOOTHING_CYCLES)
        else:
            state_window_size_sec = max(fine_state_window_sec, window_size_sec)
    else:
        state_window_size_sec = fine_state_window_sec

    window_rms = _window_rms(signal, sample_rate, state_window_size_sec)
    if n_states == 3:
        states = auto_calibrate_states_off_idle_load(window_rms)
    else:
        states = auto_calibrate_states(window_rms, n_states=n_states)

    return {
        "window_size_sec": window_size_sec,
        "window_size_info": window_info,
        "state_window_size_sec": state_window_size_sec,
        "state_window_size_info": state_window_info,
        "dwelling_fraction": dwelling_fraction,
        "states": states,
        "n_windows": len(window_rms),
    }
