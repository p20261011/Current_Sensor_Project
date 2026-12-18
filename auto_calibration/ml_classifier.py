"""
auto_calibration/ml_classifier.py
The ML-generalization experiment, turned into something a machine can
actually be "calibrated" with: instead of fitting a GMM or hardcoded
percentiles on a machine's OWN recording, this trains one gradient-boosted
classifier on a FEW OTHER machines (with ground-truth idle/normal/peak
labels) and applies it, unmodified, to a machine it has never seen --
not just a new machine_id, a whole new machine_type.

Validated (see the "Today's Progress" deck / conversation): trained on
3 of the 4 predictive_maintenance_v3.csv machine types, tested on the 4th,
leave-one-type-out accuracy is ~96-98%, with idle/normal recall at
97-100% and peak recall (rare, ~6% of rows, easily confused with a brief
spike in normal) at 74-86% -- up from an initial 29-74% baseline, after
adding the elevated_run_length feature and class-balanced training
weights (see peak_experiments.py ablation: this combination recovered
nearly all the peak-recall gain of every variant tried, including a
richer rolling window, without that variant's accuracy cost on CNC).

Only features computed RELATIVE to a machine's own baseline are used
(never raw amps) -- that's what lets a model trained on, say, CNC +
Compressor + Robotic Arm say anything useful about a Pump it has never
seen a single reading from.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

DATASET_PATH = Path(__file__).resolve().parent.parent / "archive" / "predictive_maintenance_v3.csv"
MODELS_DIR = Path(__file__).resolve().parent / "ml_models"

FEATURES = ["zscore", "ratio_to_idle_floor", "rate_of_change", "rolling_std", "elevated_run_length"]
ELEVATED_ZSCORE_THRESHOLD = 1.0
LABELS = ["idle", "normal", "peak"]
_label_to_idx = {label: i for i, label in enumerate(LABELS)}


def build_features(values: np.ndarray) -> np.ndarray:
    """
    The same four scale-invariant features validated in the leave-one-
    machine-type-out experiment, computed for ONE machine's own current
    readings (in order). Every statistic (mean, std, idle floor) is this
    machine's own -- nothing here depends on what any other machine reads.
    """
    c = pd.Series(np.asarray(values, dtype=np.float64))
    mean, std = c.mean(), c.std() + 1e-9
    idle_floor = np.percentile(c.dropna(), 5)

    zscore = (c - mean) / std
    ratio_to_idle_floor = c / (idle_floor + 1e-9)
    rate_of_change = c.diff().fillna(0.0)
    rolling_std = c.rolling(5, min_periods=1).std().fillna(0.0)

    # Duration signal: how many consecutive prior readings (including this
    # one) have had an elevated zscore -- separates a sustained peak from a
    # brief spike that looks identical in a single window. This is a
    # run-length over the feature itself, never the label, so it's valid
    # at inference time.
    elevated = (zscore > ELEVATED_ZSCORE_THRESHOLD).astype(int)
    run_length = elevated.groupby((elevated != elevated.shift()).cumsum()).cumcount() + 1
    elevated_run_length = (run_length * elevated).astype(float)

    return np.column_stack(
        [zscore, ratio_to_idle_floor, rate_of_change, rolling_std, elevated_run_length]
    )


def _build_training_table(exclude_machine_type: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATASET_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    df = df[df["machine_type"] != exclude_machine_type]
    df = df.dropna(subset=["current_phase_avg", "operating_mode"])

    feats, labels = [], []
    for _, g in df.groupby("machine_id"):
        feats.append(build_features(g["current_phase_avg"].to_numpy()))
        labels.append(g["operating_mode"].map(_label_to_idx).to_numpy())
    return np.vstack(feats), np.concatenate(labels)


def _balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    """Weight each row inversely to its class's frequency, so peak (~6%
    of rows) isn't drowned out by idle/normal during training."""
    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes, counts))
    return np.array([len(y) / (len(classes) * freq[yi]) for yi in y])


def train_holdout_model(exclude_machine_type: str) -> HistGradientBoostingClassifier:
    """Train on every machine_type EXCEPT exclude_machine_type -- a genuine
    leave-one-machine-type-out model, not just leave-one-machine-out."""
    X, y = _build_training_table(exclude_machine_type)
    clf = HistGradientBoostingClassifier(max_depth=4, random_state=0)
    clf.fit(X, y, sample_weight=_balanced_sample_weight(y))
    return clf


def model_path(exclude_machine_type: str) -> Path:
    safe = exclude_machine_type.lower().replace(" ", "_")
    return MODELS_DIR / f"holdout_{safe}.joblib"


def load_or_train_holdout_model(exclude_machine_type: str) -> HistGradientBoostingClassifier:
    path = model_path(exclude_machine_type)
    if path.exists():
        return joblib.load(path)
    clf = train_holdout_model(exclude_machine_type)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path)
    return clf


def classify_signal_ml(values: np.ndarray, model: HistGradientBoostingClassifier) -> list[dict]:
    """
    Classify a whole machine's current readings with a trained holdout
    model, in the same per-window result shape classify_value() returns --
    so this drops into the existing results list unmodified. No debounce:
    at this dataset's ~16-minute reading spacing, each window already
    represents a long enough span that per-window flicker isn't the
    problem debouncing exists to solve (the same reasoning cnc_machine's
    debounce_sec_override=0.0 already uses).
    """
    values = np.asarray(values, dtype=np.float64)
    X = build_features(values)
    pred = model.predict(X)
    proba = model.predict_proba(X)

    results = []
    for v, idx, p in zip(values, pred, proba):
        idx = int(idx)
        label = LABELS[idx] if idx < len(LABELS) else f"state_{idx}"
        results.append(
            {
                "state": label,
                "state_index": idx,
                "value": float(v),
                "z_score": None,
                "is_anomaly": False,
                "confidence": float(p[idx]),
                "raw_state_index": idx,
                "raw_state": label,
            }
        )
    return results


def build_calibration_profile(values: np.ndarray, sample_rate: float, exclude_machine_type: str) -> dict:
    """
    A calibration dict in the SAME shape every other machine's profile
    uses (persistence.save_calibration expects this), so the existing
    mobile API/app read it without any schema changes -- cluster
    means/stds/thresholds here are descriptive (derived from the model's
    own predictions on this machine), not the mechanism: the mechanism is
    classify_signal_ml(), used at request time (see mobile_api/main.py's
    "ml_gradient_boosted" branch).
    """
    model = load_or_train_holdout_model(exclude_machine_type)
    results = classify_signal_ml(values, model)

    means, stds, counts = [], [], []
    for i in range(len(LABELS)):
        group = np.array([r["value"] for r in results if r["state_index"] == i])
        if len(group) == 0:
            group = np.array([np.nan])
        means.append(float(np.nanmean(group)))
        stds.append(float(np.nanstd(group)) if len(group) > 1 else 1e-6)
        counts.append(len(group))

    total = sum(counts) or 1
    thresholds = [
        (means[i] + means[i + 1]) / 2 for i in range(len(means) - 1) if not (np.isnan(means[i]) or np.isnan(means[i + 1]))
    ]

    return {
        "window_size_sec": 1.0 / sample_rate,
        "window_size_info": {"method": "ml_holdout_passthrough"},
        "state_window_size_sec": 1.0 / sample_rate,
        "state_window_size_info": {"method": "ml_holdout_passthrough"},
        "dwelling_fraction": None,
        "n_windows": len(values),
        "debounce_sec_override": 0.0,
        "states": {
            "thresholds": thresholds,
            "cluster_means": means,
            "cluster_stds": stds,
            "cluster_weights": [c / total for c in counts],
            "separation_scores": [],
            "well_separated": True,
            "n_states_used": len(LABELS),
            "labels": LABELS,
            "method": "ml_gradient_boosted",
            "held_out_machine_type": exclude_machine_type,
        },
    }
