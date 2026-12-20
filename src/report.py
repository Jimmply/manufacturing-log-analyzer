"""
Diagnostic report generator.

Takes LLM analysis results and produces formatted Markdown reports
suitable for engineering teams and operations managers.
"""

from datetime import datetime
from pathlib import Path

from .analyzer import DiagnosisResult, FleetSummary


def _cell(value) -> str:
    """Make text safe for a Markdown table cell (no pipes or line breaks)."""
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _hours(value) -> str:
    try:
        return f"{float(value):g}h"
    except (TypeError, ValueError):
        return "—"


def _severity_badge(severity: str) -> str:
    """Return a text badge for severity level."""
    badges = {
        "CRITICAL": "🔴 CRITICAL",
        "HIGH": "🟠 HIGH",
        "MEDIUM": "🟡 MEDIUM",
        "LOW": "🟢 LOW",
    }
    return badges.get(severity, f"⚪ {severity}")


def _priority_badge(priority: str) -> str:
    badges = {
        "IMMEDIATE": "⚡ IMMEDIATE",
        "NEXT_SHIFT": "📋 NEXT SHIFT",
        "SCHEDULED": "📅 SCHEDULED",
        "THIS_WEEK": "📋 THIS WEEK",
        "THIS_MONTH": "📅 THIS MONTH",
    }
    return badges.get(priority, priority)


def generate_diagnosis_section(diagnosis: DiagnosisResult) -> str:
    """Generate a report section for a single diagnosis."""
    lines = []
    lines.append(f"### Machine `{diagnosis.machine_id}` — {diagnosis.start} → {diagnosis.end}")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|-------|-------|")
    lines.append(f"| **Root Cause** | {_cell(diagnosis.root_cause)} |")
    lines.append(f"| **Failure Mode** | `{diagnosis.failure_mode}` |")
    lines.append(f"| **Confidence** | {diagnosis.confidence:.0%} |")
    lines.append(f"| **Severity** | {_severity_badge(diagnosis.severity_assessment)} |")
    lines.append("")

    if diagnosis.evidence:
        lines.append("**Evidence:**")
        for ev in diagnosis.evidence:
            lines.append(f"- {ev}")
        lines.append("")

    if diagnosis.recommended_actions:
        lines.append("**Recommended Actions:**")
        lines.append("")
        lines.append("| Priority | Action | Est. Downtime |")
        lines.append("|----------|--------|---------------|")
        for action in diagnosis.recommended_actions:
            pri = _priority_badge(str(action.get("priority", "")))
            act = _cell(action.get("action", ""))
            dt = _hours(action.get("estimated_downtime_hours"))
            lines.append(f"| {pri} | {act} | {dt} |")
        lines.append("")

    if diagnosis.parts_at_risk:
        lines.append(f"**Parts at Risk:** {', '.join(diagnosis.parts_at_risk)}")
        lines.append("")

    if diagnosis.pattern_notes:
        lines.append(f"**Pattern Notes:** {diagnosis.pattern_notes}")
        lines.append("")

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def generate_fleet_section(summary: FleetSummary) -> str:
    """Generate the fleet summary section."""
    lines = []
    lines.append("## Fleet Summary")
    lines.append("")
    lines.append(f"> {summary.executive_summary}")
    lines.append("")

    if summary.top_issues:
        lines.append("### Top Issues")
        lines.append("")
        for i, issue in enumerate(summary.top_issues, 1):
            machines = ", ".join(map(str, issue.get("affected_machines") or []))
            lines.append(f"**{i}. {issue.get('issue', '')}**")
            lines.append(f"- Affected: `{machines}`")
            lines.append(f"- Frequency: {issue.get('frequency', 'N/A')}")
            lines.append(f"- Impact: {issue.get('business_impact', 'N/A')}")
            lines.append("")

    if summary.maintenance_priorities:
        lines.append("### Maintenance Priorities")
        lines.append("")
        lines.append("| Priority | Action | Machines | Rationale |")
        lines.append("|----------|--------|----------|-----------|")
        for mp in summary.maintenance_priorities:
            pri = _priority_badge(str(mp.get("priority", "")))
            machines = _cell(", ".join(map(str, mp.get("machines") or [])))
            lines.append(
                f"| {pri} | {_cell(mp.get('action', ''))} | `{machines}` | {_cell(mp.get('rationale', ''))} |"
            )
        lines.append("")

    if summary.trend_alerts:
        lines.append("### Trend Alerts")
        lines.append("")
        for alert in summary.trend_alerts:
            lines.append(f"- ⚠️ {alert}")
        lines.append("")

    if summary.estimated_downtime_savings_hours:
        lines.append(
            f"**Estimated Downtime Savings:** "
            f"{summary.estimated_downtime_savings_hours:.1f} hours "
            f"(if all recommended actions are completed)"
        )
        lines.append("")

    return "\n".join(lines)


def generate_patterns_section(patterns: dict) -> str:
    """Section for recurring failure patterns (see detect_recurring_patterns)."""
    lines = ["## Recurring Patterns", ""]
    lines.append(f"- **Dominant failure mode:** `{patterns.get('dominant_mode', 'UNKNOWN')}`")
    offenders = patterns.get("repeat_offenders") or []
    lines.append(
        f"- **Repeat offenders:** {', '.join(f'`{m}`' for m in offenders) if offenders else 'none'}"
    )
    by_mode = patterns.get("by_mode") or {}
    if by_mode:
        modes = ", ".join(f"{m}: {n}" for m, n in sorted(by_mode.items(), key=lambda kv: -kv[1]))
        lines.append(f"- **Diagnoses by mode:** {modes}")
    lines.append("")
    return "\n".join(lines)


def generate_evaluation_section(evaluation: dict) -> str:
    """Section scoring LLM classifications against ground-truth labels."""
    lines = ["## Classification Accuracy (vs. ground truth)", ""]
    if evaluation.get("accuracy") is None:
        lines.append(
            "No labeled windows were analyzed successfully, so accuracy can't be computed."
        )
    else:
        lines.append(
            f"**{evaluation['correct']} / {evaluation['scored']} correct "
            f"({evaluation['accuracy']:.0%})** on windows with a known failure category."
        )
    if evaluation.get("failed"):
        lines.append(
            f"\n{evaluation['failed']} labeled window(s) failed to analyze and were excluded."
        )
    baseline = evaluation.get("baseline")
    if baseline and baseline.get("accuracy") is not None:
        parts = (
            ["sensor"]
            + (["error code"] if baseline.get("use_error_codes") else [])
            + (["operator note"] if baseline.get("use_notes") else [])
        )
        features = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        lines.append(
            f"\nFor reference, a random forest on {features} features, trained on the "
            f"{baseline.get('train_windows', 0)} other labeled windows, got "
            f"**{baseline['correct']} / {baseline['scored']} ({baseline['accuracy']:.0%})** "
            f"on the same windows."
        )
    confusion = evaluation.get("confusion") or {}
    if confusion:
        lines += ["", "| Actual → Predicted | Count |", "|---|---|"]
        for pair, count in sorted(confusion.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {_cell(pair)} | {count} |")
    lines.append("")
    return "\n".join(lines)


def generate_report(
    diagnoses: list[DiagnosisResult],
    fleet_summary: FleetSummary | None = None,
    stats: dict | None = None,
    provider: str | None = None,
    model: str | None = None,
    patterns: dict | None = None,
    evaluation: dict | None = None,
) -> str:
    """
    Generate a complete diagnostic report in Markdown.

    Args:
        diagnoses: List of individual failure diagnoses.
        fleet_summary: Optional fleet-level summary.
        stats: Optional dict with dataset statistics.
        provider: LLM provider name, shown in the header.
        model: LLM model name, shown in the header.
        patterns: Optional output of ManufacturingAnalyzer.detect_recurring_patterns().
        evaluation: Optional output of evaluate_diagnoses().

    Returns:
        Complete Markdown report as a string.
    """
    lines = []
    lines.append("# Manufacturing Log Diagnostic Report")
    lines.append("")
    engine = " / ".join(x for x in (provider, model) if x) or "LLM"
    lines.append(
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Analysis by {engine}*"
    )
    lines.append("")

    failed = sum(1 for d in diagnoses if getattr(d, "failed", False))
    if failed:
        lines.append(
            f"> ⚠️ {failed} of {len(diagnoses)} failure window(s) could not be analyzed "
            f"(see details below)."
        )
        lines.append("")

    # Dataset stats
    if stats:
        lines.append("## Dataset Overview")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for key, val in stats.items():
            lines.append(f"| {_cell(key)} | {_cell(val)} |")
        lines.append("")

    # Fleet summary
    if fleet_summary:
        lines.append(generate_fleet_section(fleet_summary))

    if patterns:
        lines.append(generate_patterns_section(patterns))

    if evaluation:
        lines.append(generate_evaluation_section(evaluation))

    # Individual diagnoses
    lines.append("## Detailed Failure Analysis")
    lines.append("")
    for diagnosis in diagnoses:
        lines.append(generate_diagnosis_section(diagnosis))

    return "\n".join(lines)


def save_report(report: str, path: str | Path) -> Path:
    """Save report to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(f"Report saved → {path}")
    return path
