"""Tests for the Markdown report and an end-to-end CLI run with a fake LLM."""

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).parent.parent))

import main
import src.analyzer as analyzer_module
from src.analyzer import DiagnosisResult, FleetSummary, LLMBackend
from src.generator import generate_logs, save_logs
from src.report import generate_report

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def _diag(**kw):
    base = dict(
        machine_id="LC-01",
        start="s",
        end="e",
        root_cause="Pump | seal\nworn",
        failure_mode="THERMAL",
        confidence=0.8,
        severity_assessment="HIGH",
        evidence=["temp high"],
        parts_at_risk=[],
        pattern_notes="",
        raw_response={},
        recommended_actions=[
            {"action": "Swap | pump", "priority": "IMMEDIATE", "estimated_downtime_hours": "n/a"}
        ],
    )
    base.update(kw)
    return DiagnosisResult(**base)


class TestReport:
    def test_table_cells_escaped(self):
        report = generate_report([_diag()])
        assert "Pump \\| seal worn" in report
        assert "Swap \\| pump" in report
        assert "| — |" in report  # non-numeric downtime

    def test_header_names_provider(self):
        report = generate_report([_diag()], provider="groq", model="llama")
        assert "groq / llama" in report
        assert "Claude" not in report

    def test_failed_warning_and_sections(self):
        summary = FleetSummary("All good", [], [], [], 0.0, {})
        report = generate_report(
            [_diag(), _diag(failed=True)],
            summary,
            patterns={
                "dominant_mode": "THERMAL",
                "repeat_offenders": ["LC-01"],
                "by_mode": {"THERMAL": 1},
            },
            evaluation={
                "labeled": 1,
                "scored": 1,
                "correct": 1,
                "accuracy": 1.0,
                "failed": 0,
                "confusion": {"THERMAL -> THERMAL": 1},
            },
        )
        assert "1 of 2 failure window(s) could not be analyzed" in report
        assert "## Recurring Patterns" in report
        assert "1 / 1 correct (100%)" in report


class EchoBackend(LLMBackend):
    """Answers with the failure mode named in the prompt's error codes (E-2xx -> THERMAL, ...)."""

    model = "echo"
    CODES: ClassVar[dict[str, str]] = {
        "2": "THERMAL",
        "3": "OPTICAL",
        "4": "PNEUMATIC",
        "5": "MECHANICAL",
        "6": "MATERIAL",
        "7": "ELECTRICAL",
    }

    def call(self, system_prompt, user_prompt, max_tokens):
        if "fleet-level summary" in user_prompt:
            return json.dumps(
                {
                    "executive_summary": "ok",
                    "top_issues": [],
                    "maintenance_priorities": [],
                    "trend_alerts": [],
                    "estimated_downtime_savings_hours": 1,
                }
            )
        line = next(ln for ln in user_prompt.splitlines() if ln.startswith("- Error codes:"))
        mode = self.CODES.get(line.split("E-")[1][0], "UNKNOWN") if "E-" in line else "UNKNOWN"
        return json.dumps(
            {
                "root_cause": "x",
                "failure_mode": mode,
                "confidence": 0.7,
                "severity_assessment": "HIGH",
                "evidence": [],
                "recommended_actions": [],
                "parts_at_risk": [],
                "pattern_notes": "",
            }
        )


def test_cli_analyze_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(analyzer_module, "create_backend", lambda *a, **k: EchoBackend())
    csv = save_logs(generate_logs(num_entries=400, seed=7), tmp_path / "logs.csv")
    out = tmp_path / "reports"
    args = Namespace(
        input=str(csv), output=str(out), max_windows=4, provider="gemini", model=None, api_key=None
    )
    assert main.cmd_analyze(args) == 0

    report = (out / "diagnostic_report.md").read_text()
    assert "Detailed Failure Analysis" in report
    assert "Classification Accuracy" in report
    data = json.loads((out / "diagnoses.json").read_text())
    assert len(data["diagnoses"]) == 4
    assert data["evaluation"]["scored"] == 4
    assert (out / "processed_logs.csv").exists()
    if HAS_SKLEARN:  # the LLM-vs-baseline comparison needs scikit-learn
        assert data["evaluation"]["baseline"]["scored"] == 4
        assert "random forest" in report


def test_cli_missing_columns(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("timestamp,machine_id\n2025-01-01,LC-01\n")
    args = Namespace(
        input=str(bad),
        output=str(tmp_path),
        max_windows=1,
        provider="gemini",
        model=None,
        api_key=None,
    )
    assert main.cmd_analyze(args) == 1
    assert "missing required column" in capsys.readouterr().err
