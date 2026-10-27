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

DEFAULT_STATE_LABELS_4 = ["off", "idle", "normal", "peak"]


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

    labels = (
        DEFAULT_STATE_LABELS_4
        if n_states_used == 4
        else [f"state_{i}" for i in range(n_states_used)]
    )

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
