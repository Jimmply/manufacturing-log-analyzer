"""
Traditional log parsing and feature extraction.

Handles structured fields + extracts statistical features from sensor data.
This is the 'classical' data science layer that feeds into the LLM analyzer.
"""

import warnings
from datetime import timedelta
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

SENSOR_COLS = [
    "laser_power_w",
    "temperature_c",
    "gas_pressure_psi",
    "beam_alignment_mm",
    "feed_rate_mm_min",
    "coolant_flow_lpm",
]

REQUIRED_COLS = ["timestamp", "machine_id", "severity", *SENSOR_COLS]

# Optional free-text columns: filled with "" when missing or blank, so
# downstream code never sees NaN in place of a string.
TEXT_COLS = ["error_code", "failure_category", "operator_notes"]

SEVERITY_LEVELS = ["INFO", "WARNING", "ERROR", "CRITICAL"]
SEVERITY_RANK = {level: i for i, level in enumerate(SEVERITY_LEVELS)}


def normalize_logs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean a raw log DataFrame.

    - Raises ValueError listing any required columns that are missing.
    - Parses timestamps and drops rows whose timestamp can't be parsed.
    - Upper-cases severity and fills optional text columns with "".
    - Coerces sensor columns to numbers (bad values become NaN).
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Log file is missing required column(s): {', '.join(missing)}. "
            f"Expected at least: {', '.join(REQUIRED_COLS)}"
        )

    df = df.copy()
    with warnings.catch_warnings():
        # Mixed or unusual timestamp formats make pandas warn that it is
        # falling back to per-element parsing; that's fine here.
        warnings.simplefilter("ignore", UserWarning)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    df["machine_id"] = df["machine_id"].astype(str).str.strip()
    df["severity"] = df["severity"].astype(str).str.strip().str.upper()

    for col in TEXT_COLS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()

    for col in SENSOR_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return df


def load_logs(path: str | Path | IO) -> pd.DataFrame:
    """Load manufacturing logs from a CSV path or file-like object."""
    df = pd.read_csv(path, dtype={c: str for c in TEXT_COLS}, keep_default_na=True)
    return normalize_logs(df)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract time-based features."""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["date"] = df["timestamp"].dt.date
    df["time_since_last"] = (
        df.groupby("machine_id")["timestamp"].diff().dt.total_seconds().fillna(0)
    )
    return df


def compute_sensor_stats(
    df: pd.DataFrame,
    window_hours: int = 24,
    min_periods: int = 5,
) -> pd.DataFrame:
    """
    Compute a rolling baseline (mean/std) for each sensor, per machine.

    The baseline covers the previous `window_hours` of readings on the same
    machine and deliberately EXCLUDES the current reading. Including it would
    let a spike inflate its own baseline, which caps the achievable Z-score
    and hides real anomalies. Rows with fewer than `min_periods` prior
    readings get a NaN baseline and are never flagged.
    """
    df = df.copy()
    order = df.index
    df = df.sort_values(["machine_id", "timestamp"], kind="stable")

    window = f"{window_hours}h"
    for col in SENSOR_COLS:
        means = pd.Series(np.nan, index=df.index)
        stds = pd.Series(np.nan, index=df.index)
        for _, grp in df.groupby("machine_id", sort=False):
            series = pd.Series(grp[col].to_numpy(), index=grp["timestamp"])
            roll = series.rolling(window, closed="left", min_periods=min_periods)
            means.loc[grp.index] = roll.mean().to_numpy()
            stds.loc[grp.index] = roll.std().to_numpy()
        df[f"{col}_rolling_mean"] = means
        df[f"{col}_rolling_std"] = stds

    return df.loc[order]


def flag_anomalies(
    df: pd.DataFrame,
    z_threshold: float = 2.5,
) -> pd.DataFrame:
    """
    Flag sensor readings that deviate significantly from their rolling baseline.

    Adds `<sensor>_zscore` and `<sensor>_anomaly` columns, plus
    `anomaly_count` and `is_anomaly`. Requires compute_sensor_stats() first.
    """
    df = df.copy()
    anomaly_flags = []

    for col in SENSOR_COLS:
        mean_col = f"{col}_rolling_mean"
        std_col = f"{col}_rolling_std"
        if mean_col not in df.columns or std_col not in df.columns:
            continue
        std = df[std_col].to_numpy(dtype=float)
        dev = np.abs(df[col].to_numpy(dtype=float) - df[mean_col].to_numpy(dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(std > 0, dev / std, 0.0)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        df[f"{col}_zscore"] = z
        flag_col = f"{col}_anomaly"
        df[flag_col] = z > z_threshold
        anomaly_flags.append(flag_col)

    if anomaly_flags:
        df["anomaly_count"] = df[anomaly_flags].sum(axis=1).astype(int)
    else:
        df["anomaly_count"] = 0
    df["is_anomaly"] = df["anomaly_count"] > 0
    return df


def get_severity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize event counts by severity and machine."""
    return (
        df.groupby(["machine_id", "severity"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SEVERITY_LEVELS, fill_value=0)
    )


def get_failure_windows(
    df: pd.DataFrame,
    gap_minutes: int = 60,
) -> list[dict]:
    """
    Identify contiguous failure windows — clusters of ERROR/CRITICAL
    entries on the same machine within `gap_minutes` of each other.

    Returns a list of dicts describing each failure window.
    """
    failures = df[df["severity"].isin(["ERROR", "CRITICAL"])].copy()
    if failures.empty:
        return []

    windows = []
    for machine_id, grp in failures.groupby("machine_id"):
        grp = grp.sort_values("timestamp")
        window_start = None
        window_entries = []

        for _, row in grp.iterrows():
            if window_start is None:
                window_start = row["timestamp"]
                window_entries = [row]
            elif (row["timestamp"] - window_entries[-1]["timestamp"]) <= timedelta(
                minutes=gap_minutes
            ):
                window_entries.append(row)
            else:
                # Close previous window
                windows.append(_summarize_window(machine_id, window_entries))
                window_start = row["timestamp"]
                window_entries = [row]

        if window_entries:
            windows.append(_summarize_window(machine_id, window_entries))

    return sorted(windows, key=lambda w: w["start"])


def _unique(values) -> list:
    """Order-preserving de-duplication that skips blanks and NaN."""
    seen = []
    for v in values:
        if isinstance(v, str) and v and v not in seen:
            seen.append(v)
    return seen


def _summarize_window(machine_id: str, entries: list) -> dict:
    """Summarize a failure window."""
    timestamps = [e["timestamp"] for e in entries]
    severities = [e["severity"] for e in entries]
    notes = [n for n in (e.get("operator_notes", "") for e in entries) if isinstance(n, str) and n]

    return {
        "machine_id": machine_id,
        "start": min(timestamps),
        "end": max(timestamps),
        "duration_minutes": (max(timestamps) - min(timestamps)).total_seconds() / 60,
        "event_count": len(entries),
        "max_severity": "CRITICAL" if "CRITICAL" in severities else "ERROR",
        "failure_categories": _unique(e.get("failure_category", "") for e in entries),
        "error_codes": _unique(e.get("error_code", "") for e in entries),
        "operator_notes": notes,
        "entries": entries,
    }


def rank_failure_windows(windows: list[dict]) -> list[dict]:
    """
    Order failure windows by how much they deserve an LLM call:
    CRITICAL before ERROR, then more events, then longer duration,
    then earliest first.
    """
    return sorted(
        windows,
        key=lambda w: (
            -SEVERITY_RANK.get(w["max_severity"], 0),
            -w["event_count"],
            -w["duration_minutes"],
            w["start"],
        ),
    )


def _clean(value):
    """Make a value JSON-friendly: NaN becomes None, numpy scalars become Python."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
        if isinstance(value, float) and np.isnan(value):
            return None
    return value


def prepare_for_llm(
    df: pd.DataFrame,
    failure_windows: list[dict],
    max_windows: int = 10,
    prioritize: bool = True,
) -> list[dict]:
    """
    Prepare failure windows for LLM analysis.

    Formats each window as a structured context block with sensor data,
    statistically anomalous sensors (from flag_anomalies) and operator notes.

    With `prioritize=True` (default), the most severe and largest windows are
    sent first, so a small `max_windows` budget is spent on the incidents that
    matter instead of whichever happened earliest.

    Each prepared window also carries `ground_truth_categories` (from the
    `failure_category` column, when present). It is NOT sent to the LLM; it is
    only used by evaluate_diagnoses() to score the LLM's classifications.
    """
    if prioritize:
        failure_windows = rank_failure_windows(failure_windows)

    prepared = []
    for window in failure_windows[:max_windows]:
        entries_data = []
        for entry in window["entries"]:
            item = {
                "timestamp": str(entry["timestamp"]),
                "severity": entry["severity"],
                "error_code": _clean(entry.get("error_code", "")) or "",
            }
            for col in SENSOR_COLS:
                item[col] = _clean(entry.get(col))
            anomalous = [col for col in SENSOR_COLS if bool(entry.get(f"{col}_anomaly", False))]
            if anomalous:
                item["anomalous_sensors"] = anomalous
            item["operator_notes"] = _clean(entry.get("operator_notes", "")) or ""
            entries_data.append(item)

        prepared.append(
            {
                "machine_id": window["machine_id"],
                "start": str(window["start"]),
                "end": str(window["end"]),
                "duration_minutes": round(window["duration_minutes"], 1),
                "event_count": window["event_count"],
                "max_severity": window["max_severity"],
                "error_codes": window["error_codes"],
                "entries": entries_data,
                "ground_truth_categories": window.get("failure_categories", []),
            }
        )

    return prepared
