"""Tests for the classical ML baseline, the generator's signal_strength knob and the label-leak guard."""

import hashlib
import json
import sys
from argparse import Namespace
from collections import defaultdict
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


def _windows(seed=42, n=2000, signal=1.0, realistic=True):
    logs = generate_logs(n, seed=seed, signal_strength=signal, realistic=realistic)
    df = normalize_logs(pd.DataFrame(logs))
    df = flag_anomalies(compute_sensor_stats(df))
    return get_failure_windows(df)


@pytest.fixture(scope="module")
def windows():
    return _windows()


class TestSignalStrength:
    def test_default_is_unchanged(self):
        assert generate_logs(300, seed=3) == generate_logs(300, seed=3, signal_strength=1.0)

    def test_zero_signal_keeps_sensors_in_normal_range(self):
        # Legacy data has no noise or machine offsets, so the range is exact.
        for entry in generate_logs(500, seed=5, signal_strength=0.0, realistic=False):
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
        assert sum(k.startswith("code_") for k in with_codes) == 7

    def test_missing_zscores_give_nan(self):
        window = {
            "entries": [{"laser_power_w": 2000.0, "error_code": "E-201"}],
            "event_count": 1,
            "duration_minutes": 0.0,
        }
        feats = baseline.window_features(window, use_error_codes=True)
        assert feats["laser_power_w_mean"] == 2000.0
        assert np.isnan(feats["laser_power_w_max_z"])
        assert np.isnan(feats["temperature_c_mean"])
        assert feats["code_E2xx"] == 1.0 and feats["code_E3xx"] == 0.0

    def test_label_is_majority(self):
        entries = [{"failure_category": c} for c in ["OPTICAL", "THERMAL", "THERMAL"]]
        assert baseline.window_label({"entries": entries}) == "THERMAL"
        assert baseline.window_label({"entries": [{"failure_category": ""}]}) is None


class TestNotes:
    def test_window_notes_joins_and_skips_blanks(self):
        window = {
            "entries": [
                {"operator_notes": " Lens dirty. "},
                {"operator_notes": ""},
                {"operator_notes": None},
                {"operator_notes": "Cleaned it."},
            ]
        }
        assert baseline.window_notes(window) == "Lens dirty. Cleaned it."
        assert baseline.window_notes({"entries": []}) == ""

    def test_notes_column_only_when_asked(self, windows):
        X, _, _ = baseline.build_dataset(windows[:20])
        assert baseline.NOTES_COL not in X.columns
        X, _, _ = baseline.build_dataset(windows[:20], use_notes=True)
        assert all(isinstance(t, str) for t in X[baseline.NOTES_COL])

    def test_evaluate_with_notes(self, windows):
        result = baseline.evaluate_baseline(windows, use_error_codes=True, use_notes=True)
        assert result["use_notes"] is True
        assert result["majority_accuracy"] < result["accuracy"] <= 1.0
        names = [
            name
            for name, _ in baseline.evaluate_baseline(windows, use_notes=True, top_features=50)[
                "top_features"
            ]
        ]
        assert any(n.startswith("note: ") for n in names)
        assert any(n.endswith("_max_z") for n in names)

    def test_vocabulary_comes_from_training_windows_only(self):
        train = [
            {
                "entries": [
                    {
                        "operator_notes": f"nozzle clogged {i % 2}",
                        "failure_category": c,
                        "temperature_c": 30.0 + i,
                    }
                ],
                "event_count": 1,
                "duration_minutes": 0,
            }
            for i, c in enumerate(["PNEUMATIC", "OPTICAL"] * 10)
        ]
        for i, w in enumerate(train):
            w["entries"][0]["operator_notes"] = "nozzle clogged" if i % 2 == 0 else "lens dirty"
        target = [
            {
                "entries": [{"operator_notes": "zebra unicorn"}],
                "event_count": 1,
                "duration_minutes": 0,
            }
        ]
        model_preds = baseline.predict_windows(train, target, use_notes=True)
        assert model_preds is not None and model_preds[0] in {"PNEUMATIC", "OPTICAL"}
        X, y, _ = baseline.build_dataset(train, use_notes=True)
        model = baseline.make_model(use_notes=True).fit(X, y)
        vocab = model[0].named_transformers_["notes"].vocabulary_
        assert "nozzle" in vocab and "zebra" not in vocab


class TestEvaluate:
    def test_default_data_is_learnable_but_not_trivial(self, windows):
        result = baseline.evaluate_baseline(windows)
        assert 0.5 <= result["accuracy"] <= 0.9
        assert result["majority_accuracy"] < 0.3
        assert result["train_windows"] + result["test_windows"] == len(windows)

    def test_legacy_data_is_easy(self):
        result = baseline.evaluate_baseline(_windows(realistic=False))
        assert result["accuracy"] >= 0.95

    def test_zero_signal_is_near_chance(self):
        result = baseline.evaluate_baseline(_windows(signal=0.0))
        assert result["accuracy"] < 0.4

    def test_chronological_split(self, windows, monkeypatch):
        seen = {}
        real = baseline.build_dataset

        def spy(ws, use_error_codes=False, use_notes=False):
            seen["starts"] = [w["start"] for w in ws]
            return real(ws, use_error_codes, use_notes)

        monkeypatch.setattr(baseline, "build_dataset", spy)
        baseline.evaluate_baseline(windows)
        assert seen["starts"] == sorted(seen["starts"])

    def test_too_few_windows(self, windows):
        with pytest.raises(ValueError):
            baseline.evaluate_baseline(windows[:5])

    def test_scoring_matches_llm_rule(self):
        result = baseline.score_predictions(
            ["THERMAL", "OPTICAL"], [["OPTICAL", "THERMAL"], ["PNEUMATIC"]]
        )
        assert result["correct"] == 1
        assert result["confusion"] == {"THERMAL -> THERMAL": 1, "PNEUMATIC -> OPTICAL": 1}


class TestCompareWithLLM:
    def test_same_windows_and_failed_skipped(self, windows):
        ranked = rank_failure_windows(windows)
        target = ranked[:5]

        def diag(failed):
            return DiagnosisResult(
                "m", "s", "e", "r", "THERMAL", 0.5, "HIGH", [], [], [], "", {}, failed=failed
            )

        result = baseline.compare_with_llm(target, ranked[5:], [diag(False)] * 4 + [diag(True)])
        assert result["scored"] == 4
        assert result["train_windows"] == len(ranked) - 5
        full = baseline.compare_with_llm(target, ranked[5:], use_error_codes=True, use_notes=True)
        assert full["scored"] == 5 and full["use_notes"] is True

    def test_prepared_windows_line_up(self, windows):
        # main.cmd_analyze relies on prepare_for_llm using the same ranking.
        ranked = rank_failure_windows(windows)
        prepared = prepare_for_llm(pd.DataFrame(), windows, max_windows=5)
        assert [p["start"] for p in prepared] == [str(w["start"]) for w in ranked[:5]]

    def test_not_enough_training_data(self, windows):
        assert baseline.compare_with_llm(windows[:3], windows[3:6]) is None


def _codes_only_accuracy(windows):
    """Random forest that sees only error code families: measures the code leak."""
    labeled = sorted((w for w in windows if baseline.window_label(w)), key=lambda w: w["start"])
    n_train = round(len(labeled) * 0.7)
    X, y, truth = baseline.build_dataset(labeled, use_error_codes=True)
    X = X[[c for c in X.columns if c.startswith("code_")]]
    model = baseline.make_model().fit(X.iloc[:n_train], y[:n_train])
    return baseline.score_predictions(list(model.predict(X.iloc[n_train:])), truth[n_train:])[
        "accuracy"
    ]


class TestLeakGuard:
    """No single field may give the failure category away in the default data."""

    SEEDS = (0, 1, 2)

    def test_error_codes_alone_do_not_give_the_answer(self):
        scores = [_codes_only_accuracy(_windows(seed=s)) for s in self.SEEDS]
        assert sum(scores) / len(scores) <= 0.65, scores
        # Sanity check that the guard can fail: legacy codes are a lookup table.
        assert _codes_only_accuracy(_windows(seed=0, realistic=False)) >= 0.95

    def test_sensors_alone_do_not_give_the_answer(self):
        scores = [baseline.evaluate_baseline(_windows(seed=s))["accuracy"] for s in self.SEEDS]
        assert sum(scores) / len(scores) <= 0.90, scores

    def test_no_code_family_belongs_to_one_category(self):
        families = defaultdict(set)
        for entry in generate_logs(3000, seed=1):
            if entry["failure_category"] and entry["error_code"]:
                families[entry["error_code"][:3]].add(entry["failure_category"])
        assert families, "no fault rows with codes"
        for family, cats in families.items():
            assert len(cats) >= 2, (family, cats)

    def test_some_fault_rows_have_no_code_or_a_vague_note(self):
        faults = [e for e in generate_logs(3000, seed=1) if e["failure_category"]]
        no_code = sum(not e["error_code"] for e in faults) / len(faults)
        no_note = sum(not e["operator_notes"] for e in faults) / len(faults)
        assert 0.1 < no_code < 0.35 and 0.1 < no_note < 0.35

    def test_legacy_mode_reproduces_old_data(self):
        # Hashes of the data generated before realistic mode existed.
        for seed, signal, digest in [(42, 1.0, "070b99ecb58f15d8"), (7, 0.3, "68a07e00fdef41a9")]:
            logs = generate_logs(2000, seed=seed, signal_strength=signal, realistic=False)
            assert hashlib.sha256(json.dumps(logs).encode()).hexdigest()[:16] == digest


def test_cli_baseline(tmp_path, capsys):
    csv = save_logs(generate_logs(1000, seed=11, signal_strength=0.3), tmp_path / "logs.csv")
    out = tmp_path / "baseline.json"
    args = Namespace(
        input=str(csv), test_fraction=0.3, with_codes=False, with_notes=False, output=str(out)
    )
    assert main.cmd_baseline(args) == 0
    assert "chronological split" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert 0.0 <= data["accuracy"] <= 1.0
    assert data["use_error_codes"] is False
    assert data["use_notes"] is False

    args = Namespace(
        input=str(csv), test_fraction=0.3, with_codes=True, with_notes=True, output=None
    )
    assert main.cmd_baseline(args) == 0
    assert "sensors + error codes + operator notes" in capsys.readouterr().out


def test_cli_baseline_missing_file(tmp_path):
    args = Namespace(
        input=str(tmp_path / "nope.csv"),
        test_fraction=0.3,
        with_codes=False,
        with_notes=False,
        output=None,
    )
    assert main.cmd_baseline(args) == 1
