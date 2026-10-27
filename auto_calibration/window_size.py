"""
auto_calibration/window_size.py
Automatically pick an analysis window size for ANY machine's current signal
-- no human looking at the data and hand-picking a number (30s for Milling,
60s for Wave Soldering, 0.5s for the induction motor, ...).

Why this exists
----------------
This product will run against machines nobody on this team has ever seen.
There's no one available at install time to sit down, look at a chart, and
decide "this machine's window should be 45 seconds." The window size has to
be derived from the signal itself, the same way for every machine.

Method: two-tier -- prefer a real work-cycle, fall back to noise smoothing
-----------------------------------------------------------------------------
Tested against real data from every machine in this project, this file's
single autocorrelation-decay idea turned out to be only half the story.
Many industrial machines (a robot repeating a pick-and-place motion, a
conveyor on a cyclic run, a motor with a localised bearing defect) have a
genuine REPEATING WORK CYCLE -- the autocorrelation function (ACF) of their
raw signal has a strong, clean secondary peak at the cycle's lag (e.g.
Milling-style machines: none; MV Conveyer cyclic run: ~30s; EPSON Robot:
~72s; a faulty bearing: ~0.21s). When that's present, "one window = one
full cycle" is a far better, non-arbitrary definition of window size than
any heuristic -- it's measuring the machine's actual rhythm, not guessing.

Other machines (Milling -- different custom jobs every time; MV Conveyer's
irregular stop/start run; a healthy motor with no defect-driven
periodicity) have NO such repeating cycle. For those, we fall back to the
noise-decorrelation idea below.

So the public function tries periodicity detection FIRST, and only falls
back to decorrelation-based smoothing when no clean periodicity is found.

Method (fallback tier): autocorrelation decay, on the FIRST-DIFFERENCED signal
-----------------------------------------------------------------------------
1. A signal "remembers itself" for some characteristic amount of time --
   e.g. a slow 60-second mixing cycle means two readings 1 second apart are
   highly correlated (almost the same value), while two readings 90 seconds
   apart are not. That characteristic memory length is the signal's natural
   "grain size," and we find it from the autocorrelation function (ACF):
   the lag at which the ACF decays down to a small fraction of its
   zero-lag value.
2. We compute the ACF on the first difference of the signal
   (sample[t] - sample[t-1]), not the raw signal. Reason, found empirically
   on real data: most real industrial machines spend long stretches fully
   off and long stretches fully active (e.g. Milling: idle for hours, then
   cutting for hours). The RAW signal's autocorrelation is dominated by
   that slow on/off structure and reports a "natural timescale" of hours --
   technically true but useless for windowing. Differencing cancels out
   slow trends/plateaus and leaves mostly the fast, moment-to-moment
   fluctuation, which is what should actually drive window size. This is
   the same reasoning behind differencing a series before autocorrelation
   analysis in classical time-series work (e.g. ARIMA). Verified on real
   data: for Milling, raw-signal autocorrelation gave ~22,000 s; the
   differenced version gives ~10 s, matching the order of magnitude of the
   manually-chosen 30 s default. For the induction-motor dataset (short
   clips, no idle stretches), both raw and differenced agree (~0.44-0.49 s,
   close to the manually-chosen 0.5 s default) -- so differencing doesn't
   hurt when there's no macro on/off structure to remove.
3. A good window should span several of these "grains" (K_PERIODS of them)
   so that the RMS/variance computed over it is an average of several
   semi-independent chunks, not just one -- that's what makes it a
   statistically stable reading instead of a noisy one.
4. Clamp the result to a sane fraction of the total recording so a
   perfectly flat signal (no decay at all) can't produce a window that
   swallows the whole file, and so a single glitchy sample can't produce a
   near-zero window.

This deliberately only looks at the signal and its sample rate -- nothing
machine-specific is hardcoded anywhere in this file.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """FFT-based autocorrelation, normalised so acf[0] == 1."""
    x = x - np.mean(x)
    n = len(x)
    size = 1
    while size < 2 * n:
        size *= 2
    fx = np.fft.rfft(x, n=size)
    acf_full = np.fft.irfft(fx * np.conj(fx), n=size)
    acf = acf_full[: max_lag + 1]
    if acf[0] <= 0:
        return np.zeros(max_lag + 1)
    return acf / acf[0]


def _find_dominant_period(
    signal: np.ndarray,
    sample_rate: float,
    decay_frac: float = 0.5,
    peak_threshold: float = 0.5,
    min_swing: float = 0.3,
    max_lag_fraction: float = 0.5,
) -> Optional[dict]:
    """
    Look for a genuine repeating work-cycle in the RAW signal's ACF.

    Approach: skip past the initial decay from lag 0 (first lag where the
    ACF drops to `decay_frac` of its zero-lag value), then take the GLOBAL
    max of the ACF beyond that point as the candidate cycle length. Only
    accept it if that peak is both reasonably high in absolute terms
    (peak_threshold) and a real swing above its preceding trough
    (min_swing) -- this second check is what rejects slow drift/trend
    (which can make the ACF stay high for a long time without any genuine
    periodic structure) as a false "period."

    Returns None if no convincing periodicity is found.
    """
    signal = signal - np.mean(signal)
    n = len(signal)
    max_lag = min(n - 1, int(n * max_lag_fraction))
    if max_lag < 3:
        return None

    acf = _autocorrelation(signal, max_lag)

    below = np.where(acf <= decay_frac)[0]
    skip = int(below[0]) if len(below) else 1
    if skip >= len(acf) - 1:
        return None

    search = acf[skip:]
    peak_rel_idx = int(np.argmax(search))
    peak_lag = skip + peak_rel_idx
    peak_val = float(acf[peak_lag])
    trough_val = float(np.min(acf[skip : peak_lag + 1])) if peak_lag > skip else float(acf[skip])
    swing = peak_val - trough_val

    if peak_val < peak_threshold or swing < min_swing:
        return None

    return {
        "period_sec": peak_lag / sample_rate,
        "peak_acf": peak_val,
        "trough_acf": trough_val,
        "swing": swing,
    }


def auto_window_size(
    signal: np.ndarray,
    sample_rate: float,
    k_periods: float = 10.0,
    decay_threshold: float = 0.2,
    max_window_fraction: float = 0.2,
    detrend: bool = True,
    use_periodicity: bool = True,
    min_window_samples: float = 5.0,
) -> dict:
    """
    Recommend a window size (seconds) for `signal`, sampled at `sample_rate`.

    Tries, in order:
    1. Dominant-cycle detection on the raw signal (see _find_dominant_period)
       -- if the machine has a genuine repeating work cycle, one window =
       one full cycle.
    2. Noise-decorrelation on the differenced signal (the original approach)
       -- used when no clean periodicity is found (e.g. Milling: different
       custom jobs every time, no fixed cycle).

    Parameters
    ----------
    signal              : 1-D array of a representative channel (e.g. i_avg)
                          from a reasonably long, "normal operation" stretch
                          of the machine's data.
    sample_rate         : samples per second.
    k_periods           : (fallback tier only) how many decorrelation
                          periods should fit inside one window.
    decay_threshold     : (fallback tier only) ACF level (fraction of
                          zero-lag) that counts as "decorrelated."
    max_window_fraction : hard cap, as a fraction of the total recording
                          length, so the window can never swallow the whole
                          file.
    detrend             : if True (default, recommended), the fallback tier
                          computes its ACF on the first difference of the
                          signal instead of the raw signal -- see module
                          docstring for why.
    use_periodicity     : if True (default), try dominant-cycle detection
                          before falling back to noise decorrelation. Set
                          False to force the old behaviour for comparison.
    min_window_samples  : (fallback tier only) hard floor on the result, in
                          samples. Default 5 suits general feature/FFT
                          windows. Pass 1.0 when the caller wants the
                          finest-grained reliable unit instead (e.g. for
                          classifying discrete operating states, where a
                          longer window would blend together multiple real
                          states instead of isolating one -- see
                          auto_calibration/calibrate.py).

    Returns
    -------
    dict with window_size_sec plus diagnostics so the choice can be
    inspected/plotted, not just trusted blindly.
    """
    signal = np.asarray(signal, dtype=np.float64)
    signal = signal[np.isfinite(signal)]
    n = len(signal)
    total_duration_sec = n / sample_rate if sample_rate > 0 else 0.0

    if n < 10 or sample_rate <= 0:
        fallback = max(total_duration_sec / 20.0, 1.0 / max(sample_rate, 1.0))
        return {
            "window_size_sec": fallback,
            "tau_sec": None,
            "tau_samples": None,
            "period_sec": None,
            "sample_rate": sample_rate,
            "total_duration_sec": total_duration_sec,
            "method": "fallback_insufficient_data",
        }

    if use_periodicity:
        period_info = _find_dominant_period(signal, sample_rate)
        if period_info is not None:
            upper_bound = max(total_duration_sec * max_window_fraction, period_info["period_sec"])
            window_size_sec = float(np.clip(period_info["period_sec"], 0.0, upper_bound))
            return {
                "window_size_sec": window_size_sec,
                "tau_sec": None,
                "tau_samples": None,
                "period_sec": period_info["period_sec"],
                "period_peak_acf": period_info["peak_acf"],
                "period_swing": period_info["swing"],
                "sample_rate": sample_rate,
                "total_duration_sec": total_duration_sec,
                "method": "dominant_cycle",
            }

    acf_signal = np.diff(signal) if detrend else signal
    max_lag = max(1, min(len(acf_signal) - 1, int(len(acf_signal) * 0.5)))
    acf = _autocorrelation(acf_signal, max_lag)

    below = np.where(acf <= decay_threshold)[0]
    if len(below) > 0:
        tau_samples = int(below[0])
        method = "autocorrelation_decay"
    else:
        # Never decorrelates within the searched range (e.g. slow drift or
        # a near-constant signal) -- treat the whole searched range as the
        # natural timescale rather than guessing shorter.
        tau_samples = max_lag
        method = "autocorrelation_no_decay_within_range"

    tau_sec = max(tau_samples / sample_rate, 1.0 / sample_rate)
    window_size_sec = k_periods * tau_sec

    upper_bound = max(total_duration_sec * max_window_fraction, 2.0 / sample_rate)
    lower_bound = min_window_samples / sample_rate
    window_size_sec = float(np.clip(window_size_sec, lower_bound, upper_bound))

    return {
        "window_size_sec": window_size_sec,
        "tau_sec": tau_sec,
        "tau_samples": tau_samples,
        "period_sec": None,
        "sample_rate": sample_rate,
        "total_duration_sec": total_duration_sec,
        "method": method,
    }
