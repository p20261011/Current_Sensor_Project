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
DEFAULT_STATE_LABELS_3 = ["off", "idle", "load"]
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


def _off_mask(values: np.ndarray, min_windows_per_state: int) -> np.ndarray | None:
    """
    Boolean mask of windows sitting in a genuine, physical OFF floor
    (current reads exactly/near 0), or None when no such floor exists in
    this recording -- shared by both _zero_floor_split (off/on) and
    auto_calibrate_states_off_idle_load (off/idle/load), since "is this
    machine truly off right now" is the same physical question either way.

    Returns None unless BOTH hold -- each guards against a real false
    positive found while testing this against every existing machine:
      - The low readings are near ABSOLUTE zero, not merely low relative to
        this one recording's own range. Robo's idle baseline sits at
        ~0.07A out of a ~0.14A max (a real nonzero idle draw, confirmed in
        robo/data_loader.py's own docstring) -- "low for this dataset" is
        not the same claim as "physically off," so a purely relative
        threshold would wrongly fire there too.
      - The near-zero windows form one dominant, SUSTAINED block rather
        than many brief scattered dips. A continuously sweeping machine
        (Wave Soldering) grazes near its own minimum once per cycle,
        which looks identical to "some low values exist" but is NOT a
        real off period -- confirmed on Wave Soldering: its near-minimum
        windows land in 9 separate scattered runs, not one.
    """
    rng = float(values.max() - values.min())
    if rng <= 0:
        return None

    global_min = float(values.min())
    global_max = float(values.max())
    if global_min > 0.1 * max(global_max, 1e-9):
        return None

    zero_atol = global_min + 0.02 * rng
    is_zero = values <= zero_atol
    n_zero = int(is_zero.sum())
    n_on = len(values) - n_zero
    if n_zero < min_windows_per_state or n_on < min_windows_per_state:
        return None

    longest_run = 0
    current_run = 0
    for flag in is_zero:
        if flag:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    if longest_run / n_zero < 0.8:
        return None

    return is_zero


def _zero_floor_split(
    values: np.ndarray,
    min_windows_per_state: int,
    min_separation_score: float,
) -> dict | None:
    """
    Dedicated off/on split for machines whose OFF state is a hard floor
    (current reads exactly/near 0) while ON spans a wide, varying range --
    e.g. a load bank that's switched between several different draws, so
    "on" has no single characteristic level at all.

    A plain 2-component GMM fit BY MAGNITUDE can misplace this boundary:
    confirmed on a current-transformer recording whose "on" loads ranged
    roughly 4-20A with a genuine 0A tail -- GMM's lowest-mean cluster
    absorbed the low/mid "on" loads together with the real zeros (91%
    weight, mean ~6.7A) instead of isolating the true floor, because a
    free GMM fit optimizes for compact clusters, and "0A, plus everything
    from 4 to 10A" happened to be a tighter blob than "0 alone" was next to
    the huge overall spread. Since OFF here only ever physically means
    exactly/near zero, split directly on that floor instead of trusting
    the GMM's freeform magnitude clustering. See _off_mask for exactly
    when this is (and isn't) trusted.
    """
    is_zero = _off_mask(values, min_windows_per_state)
    if is_zero is None:
        return None

    zero_vals = values[is_zero]
    on_vals = values[~is_zero]

    zero_mean, zero_std = float(zero_vals.mean()), max(float(zero_vals.std()), 1e-6)
    on_mean, on_std = float(on_vals.mean()), max(float(on_vals.std()), 1e-6)
    if on_mean <= zero_mean:
        return None

    separation = (on_mean - zero_mean) / (zero_std + on_std + 1e-9)
    threshold = _boundary(zero_mean, zero_std, on_mean, on_std)

    return {
        "thresholds": [float(threshold)],
        "cluster_means": [zero_mean, on_mean],
        "cluster_stds": [zero_std, on_std],
        "cluster_weights": [len(zero_vals) / len(values), len(on_vals) / len(values)],
        "separation_scores": [float(separation)],
        "well_separated": separation >= min_separation_score,
        "n_states_used": 2,
        "labels": DEFAULT_STATE_LABELS_2,
        "method": "zero_floor",
    }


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

    if n_states_used == 2:
        # Is the GMM's "off" cluster actually anchored near the recording's
        # real floor? If not, this isn't a genuine off/on split -- see
        # _zero_floor_split's docstring. Only override when a real zero-floor
        # split both exists AND is itself well-separated, so a machine with
        # no real off period at all (e.g. a continuous sweep) still falls
        # through to the honest "not well separated" GMM answer.
        off_gap_fraction = (means[0] - values.min()) / max(values.max() - values.min(), 1e-9)
        if off_gap_fraction > 0.3:
            alt = _zero_floor_split(values, min_windows_per_state, min_separation_score)
            if alt is not None and alt["well_separated"]:
                return alt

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


def auto_calibrate_states_off_idle_load(
    window_values: np.ndarray,
    min_separation_score: float = 1.0,
    min_windows_per_state: int = 5,
    random_state: int = 0,
) -> dict:
    """
    Dedicated 3-state split for machines whose OFF state is a hard current
    floor (see _off_mask) but whose "running" time further splits into two
    meaningfully different levels -- e.g. an induction motor idling with no
    mechanical load vs actually driving one, or a current-transformer test
    rig switching between a lighter and heavier load bank. Plain
    auto_calibrate_states(n_states=3) would cluster by magnitude across the
    WHOLE signal including the zeros, which has exactly the same failure
    mode _zero_floor_split was built to fix (see its docstring) -- so this
    isolates OFF the same way first, then only clusters the remaining
    "running" values into idle/load.

    Falls back to a plain 2-state off/on split (or, if there's no genuine
    off floor at all, a plain 2-state GMM over everything) when there isn't
    enough "running" data to support a trustworthy idle/load split --
    always returns a *usable* result, same policy as the rest of this
    module, honestly reporting fewer states via n_states_used rather than
    forcing a 3-way split that isn't really there.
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

    is_off = _off_mask(values, min_windows_per_state)
    if is_off is None:
        # No genuine off floor in this recording at all -- fall back to the
        # ordinary flat 2-state GMM (still honestly flags well_separated).
        return auto_calibrate_states(
            values, n_states=2, min_separation_score=min_separation_score,
            min_windows_per_state=min_windows_per_state, random_state=random_state,
        )

    off_vals = values[is_off]
    on_vals = values[~is_off]
    off_mean, off_std = float(off_vals.mean()), max(float(off_vals.std()), 1e-6)

    if len(on_vals) < 2 * min_windows_per_state:
        # Not enough "running" data to also split into idle/load -- a
        # trustworthy off/on split is still better than forcing a fake 3-way.
        on_mean, on_std = float(on_vals.mean()), max(float(on_vals.std()), 1e-6)
        sep = (on_mean - off_mean) / (off_std + on_std + 1e-9)
        return {
            "thresholds": [_boundary(off_mean, off_std, on_mean, on_std)],
            "cluster_means": [off_mean, on_mean],
            "cluster_stds": [off_std, on_std],
            "cluster_weights": [len(off_vals) / n, len(on_vals) / n],
            "separation_scores": [float(sep)],
            "well_separated": sep >= min_separation_score,
            "n_states_used": 2,
            "labels": DEFAULT_STATE_LABELS_2,
            "method": "zero_floor",
        }

    sub = auto_calibrate_states(
        on_vals, n_states=2, min_separation_score=min_separation_score,
        min_windows_per_state=min_windows_per_state, random_state=random_state,
    )
    if sub["n_states_used"] < 2:
        # "Running" values don't themselves split into idle/load -- same
        # off/on fallback as the "not enough on data" branch above.
        on_mean, on_std = float(on_vals.mean()), max(float(on_vals.std()), 1e-6)
        sep = (on_mean - off_mean) / (off_std + on_std + 1e-9)
        return {
            "thresholds": [_boundary(off_mean, off_std, on_mean, on_std)],
            "cluster_means": [off_mean, on_mean],
            "cluster_stds": [off_std, on_std],
            "cluster_weights": [len(off_vals) / n, len(on_vals) / n],
            "separation_scores": [float(sep)],
            "well_separated": sep >= min_separation_score,
            "n_states_used": 2,
            "labels": DEFAULT_STATE_LABELS_2,
            "method": "zero_floor",
        }

    idle_mean, load_mean = sub["cluster_means"]
    idle_std, load_std = sub["cluster_stds"]
    idle_weight, load_weight = sub["cluster_weights"]

    off_idle_sep = (idle_mean - off_mean) / (off_std + idle_std + 1e-9)
    idle_load_sep = sub["separation_scores"][0]
    on_fraction = len(on_vals) / n

    return {
        "thresholds": [_boundary(off_mean, off_std, idle_mean, idle_std), sub["thresholds"][0]],
        "cluster_means": [off_mean, idle_mean, load_mean],
        "cluster_stds": [off_std, idle_std, load_std],
        "cluster_weights": [len(off_vals) / n, idle_weight * on_fraction, load_weight * on_fraction],
        "separation_scores": [float(off_idle_sep), float(idle_load_sep)],
        "well_separated": off_idle_sep >= min_separation_score and idle_load_sep >= min_separation_score,
        "n_states_used": 3,
        "labels": DEFAULT_STATE_LABELS_3,
        "method": "zero_floor_gmm",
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
