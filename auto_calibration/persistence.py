"""
auto_calibration/persistence.py
Save/load one machine's calibration -- the step that turns a Python
function call (auto_calibrate) into an actual per-machine configuration
that only has to be computed ONCE, ever, not re-run on every session.

One JSON file per machine, keyed by a machine_id the caller chooses (e.g.
"milling", "customer_42_conveyor_line_3"). Plain JSON on purpose: it's
human-readable (an engineer can open it and sanity-check the numbers),
and it's exactly the shape a future API endpoint (mobile_api-style) would
want to return/accept anyway.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


class _NumpyEncoder(json.JSONEncoder):
    """auto_calibrate()'s dicts are mostly plain floats/lists already, but
    this guards against any numpy scalar that slipped through (e.g. if a
    caller passed a numpy sample_rate) instead of failing to serialize."""

    def default(self, obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _path_for(machine_id: str, directory: Path | str) -> Path:
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in machine_id)
    return Path(directory) / f"{safe_id}.json"


def save_calibration(
    machine_id: str,
    calibration: dict,
    directory: Path | str = DEFAULT_PROFILES_DIR,
) -> Path:
    """Persist one machine's calibration dict as JSON. Returns the path written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = _path_for(machine_id, directory)
    with open(path, "w") as f:
        json.dump(calibration, f, indent=2, cls=_NumpyEncoder)
    return path


def load_calibration(machine_id: str, directory: Path | str = DEFAULT_PROFILES_DIR) -> dict:
    """Load a previously-saved calibration. Raises FileNotFoundError if none exists."""
    path = _path_for(machine_id, Path(directory))
    if not path.exists():
        raise FileNotFoundError(
            f"No saved calibration for machine_id={machine_id!r} (looked at {path}). "
            "Run auto_calibrate() and save_calibration() first."
        )
    with open(path) as f:
        return json.load(f)


def has_calibration(machine_id: str, directory: Path | str = DEFAULT_PROFILES_DIR) -> bool:
    return _path_for(machine_id, Path(directory)).exists()


def list_calibrated_machines(directory: Path | str = DEFAULT_PROFILES_DIR) -> list[str]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))
