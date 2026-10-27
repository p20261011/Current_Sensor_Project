"""
auto_calibration/live_classifier.py
Turn a one-time calibration (from auto_calibrate) into an ongoing "what is
the machine doing right now" signal -- the piece that actually gets called
on every new reading once a machine is set up, not just once at install.

This is deliberately separate from auto_calibrate(): calibration runs once
per machine and is expensive-ish (ACF + GMM over a whole baseline
recording); classification runs continuously and has to be cheap (just a
threshold lookup).

Everything here works on plain dicts/floats so it's trivial to serve over
an API later (same pattern mobile_api/main.py already uses for Milling) --
no numpy types leak into the returned result.
"""

from __future__ import annotations

import numpy as np

from .calibrate import _window_rms


def classify_value(value: float, calibration: dict, anomaly_z_threshold: float = 4.0) -> dict:
    """
    Classify one already-computed reading (e.g. one window's RMS current)
    against a saved calibration.

    Parameters
    ----------
    value               : a single current reading (same units/channel the
                          calibration was built from -- e.g. RMS of one
                          state-window's worth of i_avg).
    calibration         : the dict returned by auto_calibration.calibrate.
                          auto_calibrate().
    anomaly_z_threshold : how many standard deviations away from the
                          nearest known state's mean counts as "doesn't fit
                          any known state" (a basic overload/anomaly flag --
                          NOT the deeper ML fault model, just "this doesn't
                          look like anything we calibrated on").

    Returns
    -------
    dict with:
      state            : label string (e.g. "idle"), or None if there's no
                        usable calibration at all.
      state_index      : 0-based index into the sorted states, ascending
                        by current level.
      value            : the input value, echoed back.
      z_score          : how many std-devs from the matched state's mean.
      is_anomaly       : True if z_score exceeds anomaly_z_threshold --
                        "outside anything we've seen calibrated as normal."
      confidence       : the weaker of the two separation scores bordering
                        this state (or the one score it has, for an edge
                        state) -- a rough "how trustworthy is this specific
                        label" indicator. Low confidence means the
                        calibration itself found this state blurred into
                        its neighbour (e.g. Milling's normal/peak split),
                        so the label is still returned but shouldn't be
                        trusted as strongly as a high-confidence one.
    """
    states = calibration.get("states", {})
    means = states.get("cluster_means") or []
    stds = states.get("cluster_stds") or []
    labels = states.get("labels") or []
    thresholds = states.get("thresholds") or []
    separation_scores = states.get("separation_scores") or []

    if not means:
        return {
            "state": None,
            "state_index": None,
            "value": float(value),
            "z_score": None,
            "is_anomaly": None,
            "confidence": None,
            "reason": "no_usable_calibration",
        }

    state_index = 0
    for t in thresholds:
        if value >= t:
            state_index += 1
        else:
            break
    state_index = min(state_index, len(means) - 1)

    nearest_mean = means[state_index]
    nearest_std = max(stds[state_index], 1e-6)
    z = abs(value - nearest_mean) / nearest_std
    is_anomaly = z > anomaly_z_threshold

    bordering = [
        separation_scores[i]
        for i in (state_index - 1, state_index)
        if 0 <= i < len(separation_scores)
    ]
    confidence = float(min(bordering)) if bordering else None

    label = labels[state_index] if state_index < len(labels) else f"state_{state_index}"

    return {
        "state": label,
        "state_index": state_index,
        "value": float(value),
        "z_score": float(z),
        "is_anomaly": bool(is_anomaly),
        "confidence": confidence,
    }


def classify_signal(signal: np.ndarray, sample_rate: float, calibration: dict) -> list[dict]:
    """
    Classify a whole signal at once, windowed at the SAME state-window size
    the calibration itself was built with (critical: reusing the
    calibration's own state_window_size_sec, not recomputing a new one, is
    what makes live readings comparable to the clusters they're being
    matched against).
    """
    window_size_sec = calibration["state_window_size_sec"]
    window_values = _window_rms(np.asarray(signal, dtype=np.float64), sample_rate, window_size_sec)
    return [classify_value(v, calibration) for v in window_values]
