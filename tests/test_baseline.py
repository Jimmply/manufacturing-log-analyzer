"""Tests for the classical ML baseline and the generator's signal_strength knob."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

pytest.importorskip("sklearn")

import main
from src import baseline
from src.analyzer import DiagnosisResult
from src.generator import SENSOR_RANGES, generate_logs, save_logs
from src.parser import (
    compute_sensor_stats,
    flag_anomalies,
    get_failure_windows,
    normalize_logs,
    prepare_for_llm,
    rank_failure_windows,
)


def _windows(seed=42, n=2000, signal=1.0):
    df = normalize_logs(pd.DataFrame(generate_logs(n, seed=seed, signal_strength=signal)))
    df = flag_anomalies(compute_sensor_stats(df))
    return get_failure_windows(df)


@pytest.fixture(scope="module")
def windows():
    return _windows()


class TestSignalStrength:
    def test_default_is_unchanged(self):
        assert generate_logs(300, seed=3) == generate_logs(300, seed=3, signal_strength=1.0)

    def test_zero_signal_keeps_sensors_in_normal_range(self):
        for entry in generate_logs(500, seed=5, signal_strength=0.0):
            for name, (lo, hi) in SENSOR_RANGES.items():
                assert lo - 0.01 <= entry[name] <= hi + 0.01, (name, entry[name])

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            generate_logs(10, signal_strength=1.5)


class TestFeatures:
    def test_feature_columns(self, windows):
        feats = baseline.window_features(windows[0])
        assert "temperature_c_mean" in feats and "temperature_c_max_z" in feats
        assert not any(k.startswith("code_") for k in feats)
        with_codes = baseline.window_features(windows[0], use_error_codes=True)
        assert sum(k.startswith("code_") for k in with_codes) == 6

    def test_missing_zscores_give_nan(self):
        window = {"entries": [{"laser_power_w": 2000.0, "error_code": "E-201"}],
                  "event_count": 1, "duration_minutes": 0.0}
        feats = baseline.window_features(window, use_error_codes=True)
        assert feats["laser_power_w_mean"] == 2000.0
        assert np.isnan(feats["laser_power_w_max_z"])
        assert np.isnan(feats["temperature_c_mean"])
        assert feats["code_E2xx"] == 1.0 and feats["code_E3xx"] == 0.0

    def test_label_is_majority(self):
        entries = [{"failure_category": c} for c in ["OPTICAL", "THERMAL", "THERMAL"]]
        assert baseline.window_label({"entries": entries}) == "THERMAL"
        assert baseline.window_label({"entries": [{"failure_category": ""}]}) is None


class TestEvaluate:
    def test_strong_signal_is_easy(self, windows):
        result = baseline.evaluate_baseline(windows)
        assert result["accuracy"] >= 0.95
        assert result["majority_accuracy"] < 0.3
        assert result["train_windows"] + result["test_windows"] == len(windows)

    def test_zero_signal_is_near_chance(self):
        result = baseline.evaluate_baseline(_windows(signal=0.0))
        assert result["accuracy"] < 0.4

    def test_chronological_split(self, windows, monkeypatch):
        seen = {}
        real = baseline.build_dataset

        def spy(ws, use_error_codes=False):
            seen["starts"] = [w["start"] for w in ws]
            return real(ws, use_error_codes)

        monkeypatch.setattr(baseline, "build_dataset", spy)
        baseline.evaluate_baseline(windows)
        assert seen["starts"] == sorted(seen["starts"])

    def test_too_few_windows(self, windows):
        with pytest.raises(ValueError):
            baseline.evaluate_baseline(windows[:5])

    def test_scoring_matches_llm_rule(self):
        result = baseline.score_predictions(["THERMAL", "OPTICAL"], [["OPTICAL", "THERMAL"], ["PNEUMATIC"]])
        assert result["correct"] == 1
        assert result["confusion"] == {"THERMAL -> THERMAL": 1, "PNEUMATIC -> OPTICAL": 1}


class TestCompareWithLLM:
    def test_same_windows_and_failed_skipped(self, windows):
        ranked = rank_failure_windows(windows)
        target = ranked[:5]

        def diag(failed):
            return DiagnosisResult("m", "s", "e", "r", "THERMAL", 0.5, "HIGH", [], [], [], "", {},
                                   failed=failed)

        result = baseline.compare_with_llm(target, ranked[5:], [diag(False)] * 4 + [diag(True)])
        assert result["scored"] == 4
        assert result["train_windows"] == len(ranked) - 5

    def test_prepared_windows_line_up(self, windows):
        # main.cmd_analyze relies on prepare_for_llm using the same ranking.
        ranked = rank_failure_windows(windows)
        prepared = prepare_for_llm(pd.DataFrame(), windows, max_windows=5)
        assert [p["start"] for p in prepared] == [str(w["start"]) for w in ranked[:5]]

    def test_not_enough_training_data(self, windows):
        assert baseline.compare_with_llm(windows[:3], windows[3:6]) is None


def test_cli_baseline(tmp_path, capsys):
    csv = save_logs(generate_logs(1000, seed=11, signal_strength=0.3), tmp_path / "logs.csv")
    out = tmp_path / "baseline.json"
    args = Namespace(input=str(csv), test_fraction=0.3, with_codes=False, output=str(out))
    assert main.cmd_baseline(args) == 0
    assert "chronological split" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert 0.0 <= data["accuracy"] <= 1.0
    assert data["use_error_codes"] is False


def test_cli_baseline_missing_file(tmp_path):
    args = Namespace(input=str(tmp_path / "nope.csv"), test_fraction=0.3, with_codes=False, output=None)
    assert main.cmd_baseline(args) == 1
