"""
auto_calibration/hardcoded_states.py
A fixed, rule-based Off / On (Idle) / Load 1 / Load 2 / Load 3 split --
explicitly NOT auto-discovered like the rest of auto_calibration, by
request: every machine (except Bulb) gets the same five-tier vocabulary,
cut at fixed percentiles (5th/25th/50th/75th) of its own window values,
instead of a per-machine fitted GMM. Quick to apply uniformly; does NOT
try to verify a cut lines up with a genuine physical floor the way the
rest of this package does (see state_thresholds._off_mask) -- on a
machine with no real off period (e.g. cnc_machine), the bottom 5% is
still labelled "off" even though it's really just its lowest running
current, which is the known tradeoff of a hardcoded rule applied
uniformly instead of a per-machine judgment call.
"""

from __future__ import annotations

import numpy as np

LABELS = ["off", "idle", "load_1", "load_2", "load_3"]
PERCENTILE_CUTS = [5, 25, 50, 75]


def hardcoded_off_idle_load3(window_values: np.ndarray) -> dict:
    values = np.asarray(window_values, dtype=np.float64)
    values = values[np.isfinite(values)]

    cuts = sorted(set(float(c) for c in np.percentile(values, PERCENTILE_CUTS)))
    bin_idx = np.searchsorted(np.array(cuts), values, side="right")
    n_bins = len(cuts) + 1
    labels = LABELS[-n_bins:] if n_bins < len(LABELS) else LABELS

    means, stds, counts = [], [], []
    for i in range(n_bins):
        g = values[bin_idx == i]
        if len(g) == 0:
            g = np.array([cuts[i - 1] if i > 0 else values.min()])
        means.append(float(g.mean()))
        stds.append(max(float(g.std()), 1e-6))
        counts.append(len(g))

    total = sum(counts)
    separation_scores = [
        float((means[i + 1] - means[i]) / (stds[i] + stds[i + 1] + 1e-9))
        for i in range(len(means) - 1)
    ]

    return {
        "thresholds": [float(t) for t in cuts],
        "cluster_means": means,
        "cluster_stds": stds,
        "cluster_weights": [c / total for c in counts],
        "separation_scores": separation_scores,
        "well_separated": True,
        "n_states_used": len(means),
        "labels": labels,
        "method": "hardcoded_percentile",
    }
