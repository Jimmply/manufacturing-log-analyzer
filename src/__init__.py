"""Manufacturing Log Analyzer — LLM-powered diagnostics for production environments."""

from .analyzer import (
    DiagnosisResult,
    FleetSummary,
    ManufacturingAnalyzer,
    create_backend,
    evaluate_diagnoses,
    extract_json,
)
from .generator import generate_logs, save_logs
from .parser import (
    add_time_features,
    compute_sensor_stats,
    flag_anomalies,
    get_failure_windows,
    get_severity_summary,
    load_logs,
    normalize_logs,
    prepare_for_llm,
    rank_failure_windows,
)
from .report import generate_report, save_report

__all__ = [
    "DiagnosisResult",
    "FleetSummary",
    "ManufacturingAnalyzer",
    "add_time_features",
    "compute_sensor_stats",
    "create_backend",
    "evaluate_diagnoses",
    "extract_json",
    "flag_anomalies",
    "generate_logs",
    "generate_report",
    "get_failure_windows",
    "get_severity_summary",
    "load_logs",
    "normalize_logs",
    "prepare_for_llm",
    "rank_failure_windows",
    "save_logs",
    "save_report",
]
