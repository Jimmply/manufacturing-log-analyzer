"""Tests for the manufacturing log parser module."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generator import generate_logs, save_logs
from src.parser import (
    add_time_features,
    compute_sensor_stats,
    flag_anomalies,
    get_failure_windows,
    get_severity_summary,
    load_logs,
    prepare_for_llm,
)


@pytest.fixture
def sample_logs(tmp_path):
    """Generate a small reproducible dataset for testing."""
    logs = generate_logs(num_entries=500, seed=42)
    path = tmp_path / "test_logs.csv"
    save_logs(logs, path)
    return path


@pytest.fixture
def df(sample_logs):
    """Load and return a DataFrame from sample logs."""
    return load_logs(sample_logs)


class TestGenerator:
    def test_generates_correct_count(self):
        logs = generate_logs(num_entries=100, seed=1)
        assert len(logs) == 100

    def test_deterministic_with_seed(self):
        logs1 = generate_logs(num_entries=50, seed=99)
        logs2 = generate_logs(num_entries=50, seed=99)
        assert logs1 == logs2

    def test_has_required_fields(self):
        logs = generate_logs(num_entries=10, seed=1)
        required = {
            "timestamp",
            "machine_id",
            "operator",
            "shift",
            "material",
            "severity",
            "error_code",
            "failure_category",
            "laser_power_w",
            "temperature_c",
            "gas_pressure_psi",
            "beam_alignment_mm",
            "feed_rate_mm_min",
            "coolant_flow_lpm",
            "operator_notes",
        }
        assert required.issubset(set(logs[0].keys()))

    def test_save_and_load(self, tmp_path):
        logs = generate_logs(num_entries=50, seed=1)
        path = save_logs(logs, tmp_path / "test.csv")
        assert path.exists()
        df = pd.read_csv(path)
        assert len(df) == 50


class TestParser:
    def test_load_logs(self, df):
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_add_time_features(self, df):
        result = add_time_features(df)
        assert "hour" in result.columns
        assert "day_of_week" in result.columns
        assert "time_since_last" in result.columns

    def test_compute_sensor_stats(self, df):
        df = add_time_features(df)
        result = compute_sensor_stats(df)
        assert "laser_power_w_rolling_mean" in result.columns
        assert "temperature_c_rolling_std" in result.columns

    def test_flag_anomalies(self, df):
        df = add_time_features(df)
        df = compute_sensor_stats(df)
        result = flag_anomalies(df)
        assert "is_anomaly" in result.columns
        assert "anomaly_count" in result.columns
        assert result["is_anomaly"].dtype == bool

    def test_severity_summary(self, df):
        summary = get_severity_summary(df)
        assert isinstance(summary, pd.DataFrame)
        assert "INFO" in summary.columns

    def test_failure_windows(self, df):
        windows = get_failure_windows(df)
        assert isinstance(windows, list)
        for w in windows:
            assert "machine_id" in w
            assert "start" in w
            assert "event_count" in w
            assert w["event_count"] > 0

    def test_prepare_for_llm(self, df):
        windows = get_failure_windows(df)
        if windows:
            prepared = prepare_for_llm(df, windows, max_windows=3)
            assert len(prepared) <= 3
            for p in prepared:
                assert "entries" in p
                assert "machine_id" in p
                assert len(p["entries"]) > 0


class TestEdgeCases:
    def test_empty_dataframe(self):
        df = pd.DataFrame(
            columns=[
                "timestamp",
                "machine_id",
                "severity",
                "error_code",
                "failure_category",
                "operator_notes",
                "laser_power_w",
                "temperature_c",
                "gas_pressure_psi",
                "beam_alignment_mm",
                "feed_rate_mm_min",
                "coolant_flow_lpm",
            ]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        windows = get_failure_windows(df)
        assert windows == []

    def test_no_failures(self):
        logs = generate_logs(num_entries=50, seed=1)
        for log in logs:
            log["severity"] = "INFO"
            log["error_code"] = ""
        df = pd.DataFrame(logs)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        windows = get_failure_windows(df)
        assert windows == []


class TestNormalization:
    def test_missing_required_columns(self):
        import io

        with pytest.raises(ValueError, match="laser_power_w"):
            load_logs(io.StringIO("timestamp,machine_id,severity\n2025-01-01,LC-01,INFO\n"))

    def test_optional_text_columns_filled(self, tmp_path):
        logs = generate_logs(num_entries=20, seed=3)
        df = pd.DataFrame(logs).drop(columns=["failure_category", "operator_notes"])
        path = tmp_path / "minimal.csv"
        df.to_csv(path, index=False)
        loaded = load_logs(path)
        assert (loaded["failure_category"] == "").all()
        assert loaded["error_code"].isna().sum() == 0
        assert loaded["operator_notes"].isna().sum() == 0

    def test_bad_rows_handled(self):
        import io

        csv = (
            "timestamp,machine_id,severity,laser_power_w,temperature_c,gas_pressure_psi,"
            "beam_alignment_mm,feed_rate_mm_min,coolant_flow_lpm\n"
            "not-a-date,LC-01,INFO,1,1,1,1,1,1\n"
            "2025-01-01 01:00,LC-01, error ,abc,1,1,1,1,1\n"
        )
        df = load_logs(io.StringIO(csv))
        assert len(df) == 1
        assert df.loc[0, "severity"] == "ERROR"
        assert pd.isna(df.loc[0, "laser_power_w"])


class TestAnomalyDetection:
    def _steady(self, n=40, spike_at=None):
        rows = []
        base = pd.Timestamp("2025-01-01")
        for i in range(n):
            temp = 25.0 + (i % 3) * 0.5
            if i == spike_at:
                temp = 80.0
            rows.append(
                {
                    "timestamp": base + pd.Timedelta(minutes=30 * i),
                    "machine_id": "LC-01",
                    "severity": "INFO",
                    "laser_power_w": 2000.0,
                    "temperature_c": temp,
                    "gas_pressure_psi": 150.0,
                    "beam_alignment_mm": 0.02,
                    "feed_rate_mm_min": 2000.0,
                    "coolant_flow_lpm": 10.0,
                }
            )
        return pd.DataFrame(rows)

    def test_single_spike_is_flagged(self):
        # Regression: when a reading was part of its own baseline, a lone
        # spike among a handful of readings could never exceed z = 2.5.
        df = flag_anomalies(compute_sensor_stats(self._steady(spike_at=30)))
        assert bool(df.loc[30, "temperature_c_anomaly"])
        assert df["temperature_c_anomaly"].sum() == 1

    def test_needs_history_before_flagging(self):
        df = flag_anomalies(compute_sensor_stats(self._steady(spike_at=2)))
        assert not df["is_anomaly"].any()

    def test_preserves_row_order(self, df):
        result = compute_sensor_stats(df)
        assert list(result["timestamp"]) == list(df["timestamp"])

    def test_anomalies_concentrate_on_failures(self, df):
        result = flag_anomalies(compute_sensor_stats(df))
        flagged = result[result["is_anomaly"]]
        assert len(flagged) > 0
        assert flagged["severity"].isin(["ERROR", "CRITICAL"]).mean() > 0.6


class TestPrioritization:
    def test_prepare_for_llm_puts_worst_windows_first(self, df):
        df = flag_anomalies(compute_sensor_stats(df))
        windows = get_failure_windows(df)
        prepared = prepare_for_llm(df, windows, max_windows=5)
        severities = [p["max_severity"] for p in prepared]
        assert severities == sorted(severities, key=lambda s: s != "CRITICAL")
        counts = [
            p["event_count"] for p in prepared if p["max_severity"] == prepared[0]["max_severity"]
        ]
        assert counts == sorted(counts, reverse=True)

    def test_prepare_for_llm_chronological_option(self, df):
        windows = get_failure_windows(df)
        prepared = prepare_for_llm(df, windows, max_windows=5, prioritize=False)
        assert [p["start"] for p in prepared] == [str(w["start"]) for w in windows[:5]]

    def test_prepared_entries_are_json_safe(self, df):
        import json

        df = flag_anomalies(compute_sensor_stats(df))
        prepared = prepare_for_llm(df, get_failure_windows(df), max_windows=10)
        text = json.dumps(prepared, allow_nan=False)
        assert "anomalous_sensors" in text
