"""Tests for the LLM analyzer layer, using fake backends (no API keys or SDKs needed)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analyzer import (
    DiagnosisResult,
    LLMBackend,
    ManufacturingAnalyzer,
    OpenAICompatibleBackend,
    create_backend,
    evaluate_diagnoses,
    extract_json,
)

GOOD = {
    "root_cause": "Coolant pump bearing failure",
    "failure_mode": "THERMAL",
    "confidence": 0.85,
    "severity_assessment": "HIGH",
    "evidence": ["temperature_c reached 78C"],
    "recommended_actions": [
        {"action": "Replace pump", "priority": "IMMEDIATE", "estimated_downtime_hours": 3}
    ],
    "parts_at_risk": ["coolant pump"],
    "pattern_notes": "Temp rose over 40 min",
}

WINDOW = {
    "machine_id": "LC-01",
    "start": "2025-01-01 00:00:00",
    "end": "2025-01-01 00:30:00",
    "duration_minutes": 30.0,
    "event_count": 2,
    "max_severity": "CRITICAL",
    "error_codes": ["E-201"],
    "entries": [{"timestamp": "2025-01-01 00:00:00", "severity": "ERROR"}],
    "ground_truth_categories": ["THERMAL"],
}


class ScriptedBackend(LLMBackend):
    """Returns (or raises) the next item from a script on each call."""

    model = "fake-model"

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []

    def call(self, system_prompt, user_prompt, max_tokens):
        self.prompts.append(user_prompt)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeAPIError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def make(script, **kw):
    return ManufacturingAnalyzer(backend=ScriptedBackend(script), retry_base_delay=0, **kw)


class TestExtractJson:
    def test_bare(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_surrounded_by_prose(self):
        assert extract_json('Sure! Here it is:\n{"a": {"b": 2}}\nHope that helps.') == {
            "a": {"b": 2}
        }

    @pytest.mark.parametrize("bad", ["", "no json here", "[1, 2]", "{broken"])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            extract_json(bad)


class TestAnalyzeWindow:
    def test_parses_good_response(self):
        d = make([json.dumps(GOOD)]).analyze_window(WINDOW)
        assert not d.failed
        assert d.failure_mode == "THERMAL"
        assert d.confidence == 0.85
        assert d.recommended_actions[0]["priority"] == "IMMEDIATE"

    def test_ground_truth_not_sent_to_llm(self):
        analyzer = make([json.dumps(GOOD)])
        window = dict(WINDOW, ground_truth_categories=["SECRET_LABEL"])
        analyzer.analyze_window(window)
        assert "SECRET_LABEL" not in analyzer.backend.prompts[0]

    def test_normalizes_sloppy_fields(self):
        sloppy = dict(
            GOOD,
            failure_mode="thermal",
            confidence="0.9",
            severity_assessment="Severe",
            evidence="single string",
            recommended_actions=["just text"],
            parts_at_risk=None,
        )
        d = make([json.dumps(sloppy)]).analyze_window(WINDOW)
        assert d.failure_mode == "THERMAL"
        assert d.confidence == 0.9
        assert d.severity_assessment == "UNKNOWN"
        assert d.evidence == ["single string"]
        assert d.recommended_actions == [{"action": "just text"}]
        assert d.parts_at_risk == []

    def test_confidence_clamped(self):
        d = make([json.dumps(dict(GOOD, confidence=85))]).analyze_window(WINDOW)
        assert d.confidence == 1.0

    def test_unparseable_response_marks_failed(self):
        d = make(["I can't help with that"]).analyze_window(WINDOW)
        assert d.failed
        assert d.failure_mode == "UNKNOWN"
        assert "parse" in d.root_cause.lower()

    def test_empty_error_codes(self):
        analyzer = make([json.dumps(GOOD)])
        analyzer.analyze_window(dict(WINDOW, error_codes=[]))
        assert "Error codes: none" in analyzer.backend.prompts[0]


class TestRetries:
    def test_retries_rate_limit_then_succeeds(self):
        analyzer = make([FakeAPIError(429), FakeAPIError(503), json.dumps(GOOD)])
        d = analyzer.analyze_window(WINDOW)
        assert not d.failed
        assert len(analyzer.backend.prompts) == 3

    def test_does_not_retry_auth_error(self):
        analyzer = make([FakeAPIError(401), json.dumps(GOOD)])
        d = analyzer.analyze_window(WINDOW)
        assert d.failed
        assert len(analyzer.backend.prompts) == 1

    def test_gives_up_after_max_retries(self):
        analyzer = make([FakeAPIError(429)] * 3, max_retries=2)
        d = analyzer.analyze_window(WINDOW)
        assert d.failed
        assert "429" in d.root_cause

    def test_batch_survives_one_failure(self):
        analyzer = make([json.dumps(GOOD), FakeAPIError(400), json.dumps(GOOD)])
        results = analyzer.analyze_batch([WINDOW] * 3)
        assert [r.failed for r in results] == [False, True, False]


class TestFleetSummary:
    def test_skips_llm_when_everything_failed(self):
        analyzer = make([])
        failed = make(["nope"]).analyze_window(WINDOW)
        summary = analyzer.generate_fleet_summary([failed])
        assert summary.failed
        assert analyzer.backend.prompts == []

    def test_excludes_failed_diagnoses_and_coerces_hours(self):
        good = make([json.dumps(GOOD)]).analyze_window(WINDOW)
        bad = make(["nope"]).analyze_window(dict(WINDOW, machine_id="WD-02"))
        reply = {
            "executive_summary": "Fleet mostly healthy.",
            "top_issues": [{"issue": "Cooling"}, "stray string"],
            "maintenance_priorities": [],
            "trend_alerts": "single alert",
            "estimated_downtime_savings_hours": "about 12 hours",
        }
        analyzer = make([json.dumps(reply)])
        summary = analyzer.generate_fleet_summary([good, bad])
        assert not summary.failed
        assert summary.estimated_downtime_savings_hours == 12.0
        assert summary.top_issues == [{"issue": "Cooling"}]
        assert summary.trend_alerts == ["single alert"]
        assert "WD-02" not in analyzer.backend.prompts[0]


class TestPatternsAndEvaluation:
    def _diag(self, machine, mode, failed=False):
        return DiagnosisResult(
            machine, "s", "e", "rc", mode, 0.5, "HIGH", [], [], [], "", {}, failed
        )

    def test_recurring_patterns_ignore_failed(self):
        diags = [
            self._diag("LC-01", "THERMAL"),
            self._diag("LC-01", "THERMAL"),
            self._diag("WD-01", "OPTICAL"),
            self._diag("WD-01", "UNKNOWN", failed=True),
        ]
        patterns = make([]).detect_recurring_patterns(diags)
        assert patterns["repeat_offenders"] == ["LC-01"]
        assert patterns["dominant_mode"] == "THERMAL"
        assert "UNKNOWN" not in patterns["by_mode"]

    def test_evaluate(self):
        windows = [
            {"ground_truth_categories": ["THERMAL"]},
            {"ground_truth_categories": ["OPTICAL"]},
            {"ground_truth_categories": ["PNEUMATIC"]},
            {"ground_truth_categories": []},
        ]
        diags = [
            self._diag("a", "THERMAL"),
            self._diag("b", "MECHANICAL"),
            self._diag("c", "UNKNOWN", failed=True),
            self._diag("d", "THERMAL"),
        ]
        ev = evaluate_diagnoses(windows, diags)
        assert ev["labeled"] == 3
        assert ev["scored"] == 2
        assert ev["correct"] == 1
        assert ev["accuracy"] == 0.5
        assert ev["failed"] == 1
        assert ev["confusion"] == {"THERMAL -> THERMAL": 1, "OPTICAL -> MECHANICAL": 1}

    def test_evaluate_no_labels(self):
        assert evaluate_diagnoses([{}], [self._diag("a", "THERMAL")])["accuracy"] is None


class TestCreateBackend:
    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            create_backend("watson")

    def test_missing_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            create_backend("groq")


class TestOpenAIJsonModeFallback:
    """The OpenAI-compatible backend asks for JSON mode, and drops it if the server refuses."""

    def _backend(self, fail_with_status):
        calls = []

        class Completions:
            def create(self, **kwargs):
                calls.append(kwargs)
                if "response_format" in kwargs and fail_with_status:
                    raise FakeAPIError(fail_with_status)
                msg = type("M", (), {"content": '{"ok": true}'})
                choice = type("C", (), {"message": msg})
                return type("R", (), {"choices": [choice]})

        backend = OpenAICompatibleBackend.__new__(OpenAICompatibleBackend)
        backend.client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": Completions()})}
        )
        backend.model = "m"
        backend.json_mode = True
        return backend, calls

    def test_uses_json_mode(self):
        backend, calls = self._backend(None)
        assert backend.call("s", "u", 10) == '{"ok": true}'
        assert calls[0]["response_format"] == {"type": "json_object"}

    def test_falls_back_on_400(self):
        backend, calls = self._backend(400)
        assert backend.call("s", "u", 10) == '{"ok": true}'
        assert "response_format" not in calls[1]
        assert backend.json_mode is False

    def test_other_errors_propagate(self):
        backend, _ = self._backend(429)
        with pytest.raises(FakeAPIError):
            backend.call("s", "u", 10)
