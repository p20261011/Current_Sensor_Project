"""
induction_motor/data_loader.py
Load the Mendeley induction-motor current-signature dataset
(https://data.mendeley.com/datasets/gxdd74czwh/1).

Key facts about the source data:
  - 3-phase current only: "Current-A", "Current-B", "Current-C" (no I_avg
    column in the source; we compute it, same as the other pipelines)
  - True sampling rate is 10 kHz (stated on the dataset page). The source
    "Time Stamp" column only has 1-second resolution, and the number of
    rows sharing each printed second is wildly inconsistent (47 to 200+)
    — it's the logging software's write time, not a real per-sample
    clock, so we ignore it entirely and synthesise an even 10 kHz
    timeline by row order instead.
  - 39 files across 8 fault categories:
      6 bearing-fault severities (0.7, 0.9, 1.1, 1.3, 1.5, 1.7 mm), each
      split into inner-race / outer-race location x 100/200/300 W load
      -> 6 files per severity, e.g. "0.9inner-100watt.csv"
      1 broken-rotor-bar fault, split into 100/300 W load
      -> "BRB-12-4-100watt.csv", "BRB-12-4-300watt.csv"
      1 healthy-motor file (single file, no split) -> "healthy.csv"
  - Folder names (exactly as Mendeley ships them) don't matter to this
    loader: every label is parsed from the filename alone, so the files
    can sit in their original subfolders or be flattened into one
    directory -- discover_files() walks recursively either way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 10_000.0

_BEARING_RE = re.compile(
    r"^(?P<severity>\d+(?:\.\d+)?)(?P<location>inner|outer)-(?P<load>\d+)watt\.csv$",
    re.IGNORECASE,
)
_BRB_RE = re.compile(r"^BRB-12-4-(?P<load>\d+)watt\.csv$", re.IGNORECASE)


@dataclass
class FileLabel:
    fault_type: str                # "healthy" | "bearing" | "broken_rotor_bar"
    severity_mm: Optional[float]   # bearing defect size; 12.4 for the rotor-bar
                                    # crack; None for healthy
    location: Optional[str]        # "inner" | "outer"; None otherwise
    load_watts: Optional[int]      # 100 | 200 | 300; None for healthy
    source_file: str


def parse_filename(path: Path) -> Optional[FileLabel]:
    """Infer fault_type / severity / location / load from one filename."""
    name = path.name

    m = _BEARING_RE.match(name)
    if m:
        return FileLabel(
            fault_type="bearing",
            severity_mm=float(m.group("severity")),
            location=m.group("location").lower(),
            load_watts=int(m.group("load")),
            source_file=name,
        )

    m = _BRB_RE.match(name)
    if m:
        return FileLabel(
            fault_type="broken_rotor_bar",
            severity_mm=12.4,
            location=None,
            load_watts=int(m.group("load")),
            source_file=name,
        )

    if name.lower() == "healthy.csv":
        return FileLabel(
            fault_type="healthy",
            severity_mm=None,
            location=None,
            load_watts=None,
            source_file=name,
        )

    return None


def discover_files(root) -> list[tuple[Path, FileLabel]]:
    """Walk `root` recursively, match every CSV against the known naming patterns."""
    root = Path(root)
    found: list[tuple[Path, FileLabel]] = []
    unmatched: list[Path] = []
    for path in sorted(root.rglob("*.csv")):
        label = parse_filename(path)
        if label is None:
            unmatched.append(path)
            continue
        found.append((path, label))
    if unmatched:
        print(f"[induction_motor.data_loader] {len(unmatched)} file(s) matched no known naming pattern:")
        for p in unmatched:
            print(f"  - {p}")
    return found


def _load_single(path: Path, label: FileLabel) -> pd.DataFrame:
    """Load one CSV and attach a synthetic 10 kHz timeline + label columns."""
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    rename = {}
    for col in df.columns:
        cl = col.lower().replace(" ", "").replace("-", "").replace("_", "")
        if cl in ("timestamp", "time"):
            rename[col] = "timestamp_str"
        elif cl == "currenta":
            rename[col] = "i1"
        elif cl == "currentb":
            rename[col] = "i2"
        elif cl == "currentc":
            rename[col] = "i3"
    df = df.rename(columns=rename)

    for col in ("i1", "i2", "i3"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # The file is exported on a 10 kHz row grid, but the underlying sensor
    # reading only actually changes every ~45 rows on average (~218 Hz) --
    # each reading is duplicated across several rows to fill the grid
    # (confirmed empirically: run lengths are consistent regardless of
    # waveform phase, which a real flat spot in a sine wave would not be).
    # Collapse those duplicate rows back down to the real distinct
    # readings before doing anything else, so FFT/feature code sees the
    # genuine signal instead of an artificial staircase.
    total_duration_sec = len(df) / SAMPLE_RATE_HZ
    changed = (df[["i1", "i2", "i3"]].diff() != 0).any(axis=1)
    changed.iloc[0] = True
    df = df.loc[changed].reset_index(drop=True)

    n = len(df)
    # Spread the real readings evenly across the file's true total
    # duration (the 10 kHz row count is still a reliable wall-clock
    # length even though individual rows aren't independent samples).
    # This recovers each file's real effective sample rate: downstream
    # code (e.g. get_sample_rate) derives it from these timestamps the
    # same way milling/data_loader.py does, instead of trusting a single
    # hardcoded number that may vary slightly file to file.
    df["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        np.arange(n) * (total_duration_sec / n), unit="s"
    )
    df["i_avg"] = (df["i1"] + df["i2"] + df["i3"]) / 3.0

    df["fault_type"] = label.fault_type
    df["severity_mm"] = label.severity_mm
    df["location"] = label.location
    df["load_watts"] = label.load_watts
    df["source_file"] = label.source_file

    cols = [
        "timestamp", "i1", "i2", "i3", "i_avg",
        "fault_type", "severity_mm", "location", "load_watts", "source_file",
    ]
    return df[cols]


def load_dataset(root, concat: bool = True):
    """
    Load every recognised file under `root` into one labeled DataFrame
    (or, with concat=False, a dict keyed by source_file -> DataFrame).

    Each row carries: timestamp (synthetic, 10 kHz), i1, i2, i3, i_avg,
    fault_type, severity_mm, location, load_watts, source_file.
    """
    files = discover_files(root)
    frames = {label.source_file: _load_single(path, label) for path, label in files}
    if not concat:
        return frames
    return pd.concat(frames.values(), ignore_index=True)


def get_sample_rate(df: pd.DataFrame) -> float:
    """
    Estimate the real effective sample rate in Hz from the median timestamp
    gap -- the same approach milling/data_loader.py uses. Call this on ONE
    file's rows (e.g. a single source_file group), not the full concatenated
    dataset: each file's synthetic timeline restarts at the same reference
    timestamp, so a median across file boundaries would be meaningless.
    """
    if len(df) < 2:
        return SAMPLE_RATE_HZ
    diffs = df["timestamp"].diff().dropna().dt.total_seconds()
    median_dt = diffs.median()
    return 1.0 / median_dt if median_dt > 0 else SAMPLE_RATE_HZ
