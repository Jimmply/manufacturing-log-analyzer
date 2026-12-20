#!/usr/bin/env python3
"""
Manufacturing Log Analyzer — CLI

Analyzes manufacturing machine logs using traditional data science methods
combined with LLM-powered root cause analysis.

Usage:
    # Generate sample data
    python main.py generate --num-entries 2000

    # Run full analysis
    python main.py analyze --input data/sample_logs.csv --output reports/

    # Generate data + analyze in one step
    python main.py run --num-entries 2000 --max-windows 5

    # Classical ML baseline (no API key needed)
    python main.py baseline --input data/sample_logs.csv
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src import baseline as ml_baseline
from src.analyzer import PROVIDERS, ManufacturingAnalyzer, evaluate_diagnoses
from src.generator import generate_logs, save_logs
from src.parser import (
    add_time_features,
    compute_sensor_stats,
    flag_anomalies,
    get_failure_windows,
    get_severity_summary,
    load_logs,
    prepare_for_llm,
    rank_failure_windows,
)
from src.report import generate_report, save_report


def cmd_generate(args):
    """Generate synthetic manufacturing logs."""
    logs = generate_logs(
        num_entries=args.num_entries,
        start_date=args.start_date,
        seed=args.seed,
        signal_strength=args.signal,
        realistic=not args.legacy,
    )
    save_logs(logs, args.output)


def cmd_analyze(args) -> int:
    """Run full analysis pipeline on existing logs. Returns a process exit code."""
    print(f"Loading logs from {args.input}...")
    try:
        df = load_logs(args.input)
    except FileNotFoundError:
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"  → {len(df)} entries loaded")
    if df.empty:
        print("No usable log entries. Exiting.")
        return 1

    # Create the LLM client up front so a missing key or SDK fails fast,
    # before any processing or partial output.
    try:
        analyzer = ManufacturingAnalyzer(
            provider=args.provider,
            api_key=args.api_key,
            model=args.model,
        )
    except (ValueError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Traditional analysis
    print("Running feature extraction...")
    df = add_time_features(df)
    df = compute_sensor_stats(df)
    df = flag_anomalies(df)

    severity_summary = get_severity_summary(df)
    print("\nSeverity summary by machine:")
    print(severity_summary.to_string())

    anomaly_count = int(df["is_anomaly"].sum())
    print(f"\nSensor anomalies detected: {anomaly_count}")

    # Failure window detection
    print("\nIdentifying failure windows...")
    windows = get_failure_windows(df)
    print(f"  → {len(windows)} failure windows found")

    if not windows:
        print("No failure windows detected. Exiting.")
        return 0

    # Prepare for LLM (most severe / largest windows first)
    prepared = prepare_for_llm(df, windows, max_windows=args.max_windows)
    print(f"  → {len(prepared)} highest-priority windows prepared for LLM analysis")

    # LLM analysis
    print(f"\nRunning LLM analysis via {analyzer.provider} ({analyzer.model})...")

    def progress(i, total, machine_id):
        print(f"  Analyzing window {i + 1}/{total} — {machine_id}...")

    diagnoses = analyzer.analyze_batch(prepared, progress_callback=progress)
    failed = [d for d in diagnoses if d.failed]
    if failed:
        print(f"  ⚠ {len(failed)} window(s) could not be analyzed. First error:")
        print(f"    {failed[0].root_cause}")
    if len(failed) == len(diagnoses):
        print("Error: every LLM call failed, so no report was written.", file=sys.stderr)
        return 1

    # Fleet summary + recurring patterns
    print("\nGenerating fleet summary...")
    fleet_summary = analyzer.generate_fleet_summary(diagnoses)
    patterns = analyzer.detect_recurring_patterns(diagnoses)
    evaluation = evaluate_diagnoses(prepared, diagnoses)
    if evaluation["accuracy"] is not None:
        print(
            f"  Classification accuracy vs. ground truth: "
            f"{evaluation['correct']}/{evaluation['scored']} ({evaluation['accuracy']:.0%})"
        )
        # Same windows, classical model trained on all the other windows
        ranked = rank_failure_windows(windows)
        try:
            # Same inputs the LLM gets: sensors, error codes and operator notes
            comparison = ml_baseline.compare_with_llm(
                ranked[: len(prepared)],
                ranked[len(prepared) :],
                diagnoses,
                use_error_codes=True,
                use_notes=True,
            )
        except ImportError:
            comparison = None
            print("  (ML baseline skipped: pip install scikit-learn to compare)")
        if comparison:
            evaluation["baseline"] = comparison
            print(
                f"  ML baseline on the same windows: "
                f"{comparison['correct']}/{comparison['scored']} ({comparison['accuracy']:.0%})"
            )

    # Generate report
    stats = {
        "Total entries": len(df),
        "Time range": f"{df['timestamp'].min()} → {df['timestamp'].max()}",
        "Machines": ", ".join(sorted(df["machine_id"].unique())),
        "Failure windows": len(windows),
        "Windows analyzed": len(diagnoses),
        "Sensor anomalies": anomaly_count,
        "Error rate": f"{(df['severity'].isin(['ERROR', 'CRITICAL']).mean() * 100):.1f}%",
    }

    report = generate_report(
        diagnoses,
        fleet_summary,
        stats,
        provider=analyzer.provider,
        model=analyzer.model,
        patterns=patterns,
        evaluation=evaluation if evaluation["labeled"] else None,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "diagnostic_report.md"
    save_report(report, report_path)

    # Raw results, for reproducibility and further analysis
    json_path = output_dir / "diagnoses.json"
    json_path.write_text(
        json.dumps(
            {
                "provider": analyzer.provider,
                "model": analyzer.model,
                "diagnoses": [asdict(d) for d in diagnoses],
                "fleet_summary": asdict(fleet_summary),
                "patterns": patterns,
                "evaluation": evaluation,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Raw diagnoses saved → {json_path}")

    # Save processed data
    csv_path = output_dir / "processed_logs.csv"
    df.to_csv(csv_path, index=False)
    print(f"Processed data saved → {csv_path}")

    print(f"\n✅ Analysis complete! Report: {report_path}")
    return 0


def cmd_baseline(args) -> int:
    """Train and test the classical ML baseline. Needs no LLM or API key."""
    try:
        df = load_logs(args.input)
    except FileNotFoundError:
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    df = flag_anomalies(compute_sensor_stats(df))
    windows = get_failure_windows(df)
    try:
        result = ml_baseline.evaluate_baseline(
            windows,
            test_fraction=args.test_fraction,
            use_error_codes=args.with_codes,
            use_notes=args.with_notes,
        )
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    parts = (
        ["sensors"]
        + (["error codes"] if args.with_codes else [])
        + (["operator notes"] if args.with_notes else [])
    )
    features = " + ".join(parts) if len(parts) > 1 else "sensors only"
    print(f"ML baseline: random forest, {features}")
    print(
        f"  Train on the first {result['train_windows']} windows, "
        f"test on the last {result['test_windows']} (chronological split)"
    )
    print(
        f"  Accuracy: {result['correct']}/{result['scored']} ({result['accuracy']:.0%}), "
        f"majority-class guess ({result['majority_class']}): {result['majority_accuracy']:.0%}"
    )
    print("  Recall by category:")
    for cat, recall in result["per_class_recall"].items():
        print(f"    {cat:<11} {recall:.0%}")
    print("  Top features:")
    for name, imp in result["top_features"]:
        print(f"    {name:<26} {imp:.3f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Results saved → {out}")
    return 0


def cmd_run(args) -> int:
    """Generate sample data and run full analysis."""
    data_path = Path("data/sample_logs.csv")
    logs = generate_logs(
        num_entries=args.num_entries,
        seed=args.seed,
        signal_strength=args.signal,
        realistic=not args.legacy,
    )
    save_logs(logs, data_path)

    args.input = str(data_path)
    args.output = args.output or "reports"
    return cmd_analyze(args)


def _add_llm_args(sub):
    sub.add_argument(
        "-p",
        "--provider",
        type=str,
        default="gemini",
        choices=PROVIDERS,
        help="LLM provider (default: gemini, which has a free tier)",
    )
    sub.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Model name override (default: a sensible model per provider)",
    )
    sub.add_argument("--api-key", type=str, default=None, help="API key (or set the env var)")


def main():
    parser = argparse.ArgumentParser(
        description="Manufacturing Log Analyzer — LLM-powered diagnostics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Generate
    gen_parser = subparsers.add_parser("generate", help="Generate synthetic logs")
    gen_parser.add_argument("-n", "--num-entries", type=int, default=2000)
    gen_parser.add_argument("-o", "--output", type=str, default="data/sample_logs.csv")
    gen_parser.add_argument("--start-date", type=str, default="2025-01-01")
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.add_argument(
        "--signal",
        type=float,
        default=1.0,
        help="Fault signal strength in the sensors, 0 to 1 (lower is harder)",
    )
    gen_parser.add_argument(
        "--legacy",
        action="store_true",
        help="Old easy data where each error code family maps to one failure type",
    )

    # Analyze
    ana_parser = subparsers.add_parser("analyze", help="Analyze existing logs")
    ana_parser.add_argument("-i", "--input", type=str, required=True)
    ana_parser.add_argument("-o", "--output", type=str, default="reports")
    ana_parser.add_argument("--max-windows", type=int, default=10)
    _add_llm_args(ana_parser)

    # Run (generate + analyze)
    run_parser = subparsers.add_parser("run", help="Generate + analyze in one step")
    run_parser.add_argument("-n", "--num-entries", type=int, default=2000)
    run_parser.add_argument("-o", "--output", type=str, default="reports")
    run_parser.add_argument("--max-windows", type=int, default=5)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument(
        "--signal",
        type=float,
        default=1.0,
        help="Fault signal strength in the sensors, 0 to 1 (lower is harder)",
    )
    run_parser.add_argument(
        "--legacy",
        action="store_true",
        help="Old easy data where each error code family maps to one failure type",
    )
    _add_llm_args(run_parser)

    # Classical ML baseline
    base_parser = subparsers.add_parser(
        "baseline", help="Train and test a classical ML classifier (no API key needed)"
    )
    base_parser.add_argument("-i", "--input", type=str, required=True)
    base_parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.3,
        help="Share of the latest windows held out for testing (default 0.3)",
    )
    base_parser.add_argument(
        "--with-codes", action="store_true", help="Also use error code families as features"
    )
    base_parser.add_argument(
        "--with-notes",
        action="store_true",
        help="Also use operator notes (TF-IDF words and word pairs)",
    )
    base_parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Optional path for a JSON file with the results",
    )

    args = parser.parse_args()

    if args.command == "generate":
        cmd_generate(args)
        return 0
    if args.command == "analyze":
        return cmd_analyze(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "baseline":
        return cmd_baseline(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
