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


def default_debounce_sec(calibration: dict) -> float:
    """
    How long a candidate state change should have to persist before it's
    trusted, for THIS machine.

    Verified necessary on real data: raw per-window classification flickers
    constantly -- 37% of Milling's state transitions last 5 seconds or less
    (many just 1 second), which would make a live dashboard unusable.

    But the right amount of debouncing isn't one fixed number -- it depends
    on whether the machine has a genuine fast repeating work-cycle:
      - Milling has NO detected cycle (it's job-driven, not cyclic); its
        brief dips are just noise/micro-pauses within ongoing work, not
        real idle periods. These should be filtered out.
      - Conveyer HAS a genuine ~15s cycle where the belt actually, physically
        stops for ~4s every single cycle -- that's not noise, it's the real
        intended off state recurring on schedule. Debouncing that away
        would hide a real, meaningful signal.
    So: machines with a detected dominant cycle get NO debounce (their fast
    on/off is real); machines without one get debounced using their own
    computed "cycle window" (window_size_sec) as the threshold -- that
    window already represents the timescale below which this specific
    machine's fluctuations are statistically noise rather than meaningful
    state, which is exactly the right concept to reuse here.
    """
    window_info = calibration.get("window_size_info", {})
    if window_info.get("method") == "dominant_cycle":
        return 0.0
    return float(calibration.get("window_size_sec", 0.0))


class DebouncedClassifier:
    """
    Stateful wrapper around classify_value(): a candidate state change must
    persist for `debounce_sec` before it's confirmed and reported, like a
    thermostat's hysteresis. Call update() once per new reading, in order
    (this is genuinely stateful/sequential, unlike classify_value()).
    """

    def __init__(self, calibration: dict, debounce_sec: float | None = None):
        self.calibration = calibration
        if debounce_sec is None:
            debounce_sec = default_debounce_sec(calibration)
        window_sec = max(calibration.get("state_window_size_sec", 1.0), 1e-9)
        self.debounce_windows = max(1, round(debounce_sec / window_sec))
        self.confirmed_index: int | None = None
        self.candidate_index: int | None = None
        self.candidate_count = 0

    def update(self, value: float) -> dict:
        result = classify_value(value, self.calibration)
        raw_index = result["state_index"]

        if self.confirmed_index is None:
            self.confirmed_index = raw_index
            self.candidate_index = raw_index
            self.candidate_count = 0
        elif raw_index == self.confirmed_index:
            self.candidate_index = raw_index
            self.candidate_count = 0
        else:
            if raw_index == self.candidate_index:
                self.candidate_count += 1
            else:
                self.candidate_index = raw_index
                self.candidate_count = 1
            if self.candidate_count >= self.debounce_windows:
                self.confirmed_index = raw_index
                self.candidate_count = 0

        labels = self.calibration.get("states", {}).get("labels") or []
        result["raw_state_index"] = raw_index
        result["raw_state"] = result["state"]
        result["state_index"] = self.confirmed_index
        result["state"] = (
            labels[self.confirmed_index]
            if self.confirmed_index is not None and self.confirmed_index < len(labels)
            else None
        )
        return result
