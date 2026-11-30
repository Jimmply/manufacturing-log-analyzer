"""Manufacturing Log Analyzer — LLM-powered diagnostics for production environments."""

from .generator import generate_logs, save_logs
from .parser import (
    load_logs,
    normalize_logs,
    rank_failure_windows,
    add_time_features,
    compute_sensor_stats,
    flag_anomalies,
    get_severity_summary,
    get_failure_windows,
    prepare_for_llm,
)
from .analyzer import (
    ManufacturingAnalyzer,
    DiagnosisResult,
    FleetSummary,
    create_backend,
    evaluate_diagnoses,
    extract_json,
)
from .report import generate_report, save_report

__all__ = [
    "generate_logs",
    "save_logs",
    "load_logs",
    "normalize_logs",
    "rank_failure_windows",
    "add_time_features",
    "compute_sensor_stats",
    "flag_anomalies",
    "get_severity_summary",
    "get_failure_windows",
    "prepare_for_llm",
    "ManufacturingAnalyzer",
    "DiagnosisResult",
    "FleetSummary",
    "create_backend",
    "evaluate_diagnoses",
    "extract_json",
    "generate_report",
    "save_report",
]
