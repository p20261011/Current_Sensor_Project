"""
auto_calibration/state_thresholds.py
Automatically discover operating-state boundaries (e.g. OFF / IDLE / NORMAL
/ PEAK) for ANY machine, from its own windowed RMS current values -- no
human manually typing in "below 1.0A is idle, above 3.0A is peak" for each
machine the product gets installed on.

Why this exists
----------------
The concept of "a few recurring operating states" generalises across
machines (confirmed across Milling/Robo/Conveyer/Wave Soldering), but the
actual current VALUES that separate those states do not -- Milling ranges
0.06-34A, the induction-motor dataset ranges 2.1-2.9A. A fixed threshold
table per machine doesn't scale to installs nobody here will ever see.

Method: Gaussian Mixture Model (GMM) clustering
-------------------------------------------------
1. Take one RMS/mean-current value per window (NOT raw samples -- windowing
   already did the smoothing work; see auto_calibration/window_size.py and
   the module docstring there for why skipping that step isn't viable).
2. Fit a Gaussian Mixture Model with `n_states` components to those values.
   Unlike k-means, a GMM models each state as its own (mean, spread), which
   matters here: a "peak load" state is usually noisier/wider than a clean
   "idle" state, and a GMM captures that instead of assuming all states are
   equally tight.
3. Sort the fitted components by mean current (component 0 = lowest current
   = "most idle-like", ..., last component = highest = "most peak-like").
4. Compute a decision boundary between each adjacent pair of components --
   NOT the exact two-Gaussian density crossing point (that needs solving a
   quadratic with its own edge cases for equal variances), but the simpler,
   still-principled interpolation that places the boundary proportionally
   closer to whichever component is narrower (more tightly clustered):
       boundary = (mean_lo * std_hi + mean_hi * std_lo) / (std_lo + std_hi)
   This reduces to the plain midpoint when both components have equal
   spread, and shifts toward the tighter cluster when they don't (because a
   tight cluster's "territory" should end sooner -- values just outside it
   are already more surprising for that cluster than for a wide neighbour).
5. Report a separation score per boundary -- roughly "how many combined
   standard deviations apart are these two states" -- and flag the result
   as well_separated only if every boundary clears a minimum score. This is
   what lets the function honestly say "no clean separation here" instead
   of confidently drawing a boundary through what's actually one blob of
   noise (verified necessary: the induction-motor dataset's load levels
   don't show up in current magnitude at all -- see auto_calibration docs /
   chat history -- so this must be able to say so rather than force 4
   meaningless thresholds onto it).
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

DEFAULT_STATE_LABELS_2 = ["off", "on"]
DEFAULT_STATE_LABELS_4 = ["off", "idle", "normal", "peak"]


def _default_labels(n_states_used: int) -> list[str]:
    if n_states_used == 2:
        return DEFAULT_STATE_LABELS_2
    if n_states_used == 4:
        return DEFAULT_STATE_LABELS_4
    return [f"state_{i}" for i in range(n_states_used)]


def _boundary(mean_lo: float, std_lo: float, mean_hi: float, std_hi: float) -> float:
    """Approximate decision boundary between two adjacent 1-D Gaussians."""
    std_lo = max(std_lo, 1e-9)
    std_hi = max(std_hi, 1e-9)
    return (mean_lo * std_hi + mean_hi * std_lo) / (std_lo + std_hi)


def auto_calibrate_states(
    window_values: np.ndarray,
    n_states: int = 4,
    min_separation_score: float = 1.0,
    min_windows_per_state: int = 5,
    random_state: int = 0,
) -> dict:
    """
    Discover `n_states` operating-state clusters from per-window current
    values (e.g. RMS or mean current, one scalar per window).

    Parameters
    ----------
    window_values         : 1-D array, one value per window (e.g. rms_i_avg
                            from every window in a representative,
                            "normal operation" recording).
    n_states              : how many states to look for (4 to match the
                            OFF/IDLE/NORMAL/PEAK convention used elsewhere
                            in this project, but not required to be 4).
    min_separation_score   : minimum (mean_gap / combined_std) required at
                            EVERY boundary for the result to be trusted
                            (`well_separated=True`).
    min_windows_per_state  : if there isn't enough data to support
                            `n_states` components reliably, n_states is
                            reduced automatically (reported in the result).
    random_state           : GMM fit is stochastic; fixed for repeatability.

    Returns
    -------
    dict with:
      thresholds         : list of n_states-1 boundary values, ascending
      cluster_means      : fitted component means, ascending
      cluster_stds       : fitted component std-devs, ascending (aligned
                           with cluster_means)
      cluster_weights    : fitted component mixture weights, ascending
      separation_scores  : one score per boundary
      well_separated     : True only if every boundary clears the minimum
                           separation score
      n_states_used      : may be less than requested n_states if there
                           wasn't enough data
      labels             : DEFAULT_STATE_LABELS_4 if n_states_used == 4,
                           else generic "state_0".."state_k"
    """
    values = np.asarray(window_values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = len(values)

    n_states_used = max(2, min(n_states, n // max(min_windows_per_state, 1)))
    if n_states_used < 2 or n < 2 * min_windows_per_state:
        return {
            "thresholds": [],
            "cluster_means": [],
            "cluster_stds": [],
            "cluster_weights": [],
            "separation_scores": [],
            "well_separated": False,
            "n_states_used": 0,
            "labels": [],
            "method": "insufficient_data",
        }

    gm = GaussianMixture(n_components=n_states_used, n_init=5, random_state=random_state)
    gm.fit(values.reshape(-1, 1))

    means = gm.means_.flatten()
    stds = np.sqrt(gm.covariances_.flatten())
    weights = gm.weights_.flatten()

    order = np.argsort(means)
    means, stds, weights = means[order], stds[order], weights[order]

    thresholds = [
        _boundary(means[i], stds[i], means[i + 1], stds[i + 1])
        for i in range(n_states_used - 1)
    ]
    separation_scores = [
        float((means[i + 1] - means[i]) / (stds[i] + stds[i + 1] + 1e-9))
        for i in range(n_states_used - 1)
    ]
    well_separated = all(s >= min_separation_score for s in separation_scores)

    labels = _default_labels(n_states_used)

    return {
        "thresholds": [float(t) for t in thresholds],
        "cluster_means": [float(m) for m in means],
        "cluster_stds": [float(s) for s in stds],
        "cluster_weights": [float(w) for w in weights],
        "separation_scores": separation_scores,
        "well_separated": well_separated,
        "n_states_used": n_states_used,
        "labels": labels,
        "method": "gmm",
    }


def auto_calibrate_states_adaptive(
    window_values: np.ndarray,
    max_states: int = 4,
    min_states: int = 2,
    min_separation_score: float = 1.0,
    min_windows_per_state: int = 5,
    random_state: int = 0,
) -> dict:
    """
    Find how many operating states a machine ACTUALLY has, instead of
    always forcing `max_states`.

    Why this exists: forcing a fixed count (e.g. always 4, for the
    OFF/IDLE/NORMAL/PEAK convention) breaks on machines whose "running"
    range is a continuum rather than a few discrete tiers -- Milling is the
    confirmed real example: it only has 2 genuinely separable states (off,
    on), and forcing 4 makes the GMM manufacture a fake split by cutting
    that continuum into overlapping pieces (verified: two of the forced
    clusters came out with means 3.32A and 3.346A, essentially on top of
    each other, separation score 0.02). That's a worse answer than just
    saying "this machine has 2 real states."

    Approach: try n_states = max_states, max_states-1, ..., min_states, and
    keep the LARGEST count where auto_calibrate_states() reports
    well_separated=True (every single boundary clears min_separation_score)
    -- i.e. the most granular split that's still entirely trustworthy. If
    nothing clears the bar even at min_states, return the min_states result
    anyway (so the caller always gets a usable answer), still honestly
    flagged well_separated=False.
    """
    fallback = None
    tried_counts: set[int] = set()
    for k in range(max_states, min_states - 1, -1):
        result = auto_calibrate_states(
            window_values,
            n_states=k,
            min_separation_score=min_separation_score,
            min_windows_per_state=min_windows_per_state,
            random_state=random_state,
        )
        actual_k = result["n_states_used"]
        if actual_k in tried_counts:
            # Data itself already capped the achievable count below k
            # (see auto_calibrate_states' own min_windows_per_state logic)
            # -- re-fitting the same effective count again is wasted work.
            continue
        tried_counts.add(actual_k)

        if result["well_separated"]:
            return result
        fallback = result  # overwritten each time, so it ends up being the
                            # smallest count actually tried -- the safest
                            # fallback when nothing cleared the bar.
        if actual_k <= min_states:
            break

    return fallback


def _try_binary_split(
    values: np.ndarray,
    min_separation_score: float,
    min_windows_per_state: int,
    random_state: int,
):
    """
    Try splitting `values` into exactly 2 groups. Returns (low_values,
    high_values) if the split is genuinely well-separated and both sides
    have enough data, else None (meaning: treat `values` as one leaf state).
    """
    if len(values) < 2 * min_windows_per_state:
        return None
    result = auto_calibrate_states(
        values,
        n_states=2,
        min_separation_score=min_separation_score,
        min_windows_per_state=min_windows_per_state,
        random_state=random_state,
    )
    if result["n_states_used"] < 2 or not result["well_separated"]:
        return None
    threshold = result["thresholds"][0]
    lo = values[values < threshold]
    hi = values[values >= threshold]
    if len(lo) < min_windows_per_state or len(hi) < min_windows_per_state:
        return None
    return lo, hi


def _recursive_split(
    values: np.ndarray,
    depth: int,
    max_depth: int,
    min_separation_score: float,
    min_windows_per_state: int,
    random_state: int,
) -> list[np.ndarray]:
    """Recursively binary-split `values`; returns a list of leaf arrays."""
    if depth >= max_depth:
        return [values]
    split = _try_binary_split(values, min_separation_score, min_windows_per_state, random_state)
    if split is None:
        return [values]
    lo, hi = split
    return _recursive_split(
        lo, depth + 1, max_depth, min_separation_score, min_windows_per_state, random_state
    ) + _recursive_split(
        hi, depth + 1, max_depth, min_separation_score, min_windows_per_state, random_state
    )


def auto_calibrate_states_hierarchical(
    window_values: np.ndarray,
    max_depth: int = 3,
    max_total_states: int = 8,
    min_separation_score: float = 1.0,
    min_windows_per_state: int = 10,
    random_state: int = 0,
) -> dict:
    """
    Discover operating states at ANY scale, not just the dominant one.

    Why this exists: auto_calibrate_states_adaptive() does one flat GMM fit
    across the WHOLE current range. That's blind to small-but-real
    structure sitting next to large-scale structure -- verified on Milling:
    its "off" cluster (found by the flat method as one blob, ~1A) is
    actually 3 genuinely separate states (0.78A / 1.09A / 1.44A, separation
    scores 5.3 and 1.2) that are statistically invisible next to Milling's
    huge 2-34A running continuum. A flat fit spends its "attention" wherever
    the overall variance is biggest, so a small real distinction loses to a
    big messy one every time, no matter how clean the small distinction is
    on its own.

    Approach: RECURSIVE BINARY SPLITTING. At each node, try to split the
    current subset into exactly 2 groups (_try_binary_split); if that split
    is genuinely well-separated, recurse into EACH half and try again,
    independently -- so a small subset's internal structure is judged only
    against its own scale, never diluted by a much bigger subset sitting
    next to it. Recursion stops on a branch (making it a leaf = one final
    state) when a 2-way split there isn't well-separated, or max_depth is
    hit. This is the same idea as a decision tree / Jenks natural-breaks
    style recursive partitioning, just gated by our own separation-score
    honesty check at every step instead of a fixed split count.

    The OUTPUT SHAPE is identical to auto_calibrate_states()'s -- flat,
    ascending cluster_means/stds/weights/thresholds -- so nothing downstream
    (live_classifier, calibration_app, live_state_app) needs to change.
    Hierarchical search only changes HOW the states are found, not the
    shape of the answer.
    """
    values = np.asarray(window_values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = len(values)

    if n < 2 * min_windows_per_state:
        return {
            "thresholds": [],
            "cluster_means": [],
            "cluster_stds": [],
            "cluster_weights": [],
            "separation_scores": [],
            "well_separated": False,
            "n_states_used": 0,
            "labels": [],
            "method": "insufficient_data",
        }

    leaves = _recursive_split(values, 0, max_depth, min_separation_score, min_windows_per_state, random_state)
    leaves.sort(key=lambda arr: float(np.mean(arr)))

    # Safety cap: if recursion produced more leaves than max_total_states,
    # repeatedly merge whichever ADJACENT pair is least separated until
    # we're back at the cap. Keeps pathological over-splitting bounded
    # without needing to re-tune max_depth/min_separation_score per machine.
    def _leaf_stats(arrs):
        means = [float(np.mean(a)) for a in arrs]
        stds = [max(float(np.std(a)), 1e-6) for a in arrs]
        return means, stds

    while len(leaves) > max_total_states:
        means, stds = _leaf_stats(leaves)
        gaps = [
            (means[i + 1] - means[i]) / (stds[i] + stds[i + 1])
            for i in range(len(leaves) - 1)
        ]
        merge_at = int(np.argmin(gaps))
        leaves[merge_at] = np.concatenate([leaves[merge_at], leaves[merge_at + 1]])
        del leaves[merge_at + 1]

    means, stds = _leaf_stats(leaves)
    weights = [len(a) / n for a in leaves]
    n_states_used = len(leaves)

    thresholds = [
        _boundary(means[i], stds[i], means[i + 1], stds[i + 1])
        for i in range(n_states_used - 1)
    ]
    separation_scores = [
        float((means[i + 1] - means[i]) / (stds[i] + stds[i + 1] + 1e-9))
        for i in range(n_states_used - 1)
    ]
    well_separated = all(s >= min_separation_score for s in separation_scores) if separation_scores else True

    labels = _default_labels(n_states_used)

    return {
        "thresholds": [float(t) for t in thresholds],
        "cluster_means": [float(m) for m in means],
        "cluster_stds": [float(s) for s in stds],
        "cluster_weights": [float(w) for w in weights],
        "separation_scores": separation_scores,
        "well_separated": well_separated,
        "n_states_used": n_states_used,
        "labels": labels,
        "method": "hierarchical_gmm",
    }
