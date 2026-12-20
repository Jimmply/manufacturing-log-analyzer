"""
Synthetic manufacturing log generator.

Generates realistic laser cutting / welding machine logs with:
- Normal operations, warnings, errors, and critical failures
- Sensor telemetry (power, temperature, gas pressure, beam alignment)
- Operator notes (unstructured text — the key challenge for LLM analysis)
- Correlated failure patterns (e.g., temperature drift → beam misalignment → defect)

By default the data is "realistic": the answer is not handed over by any
single field. Error codes are shared between failure types, often generic
or missing; a fault's sensor signature varies in strength from event to
event and overlaps with normal machine-to-machine and shift-to-shift
variation; operator notes are often vague, blank or a wrong guess.
`realistic=False` (CLI: --legacy) reproduces the older, easy data exactly,
where every error code family maps to one failure category.
"""

import argparse
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MACHINES = ["LC-01", "LC-02", "LC-03", "WD-01", "WD-02"]
OPERATORS = ["A. Petrov", "M. Chen", "J. Rodriguez", "K. Nakamura", "S. Williams"]
MATERIALS = ["SS304", "SS316", "AL6061", "AL5052", "MILD_STEEL", "TITANIUM_GR5"]
SHIFTS = ["DAY", "SWING", "NIGHT"]

SEVERITY_WEIGHTS = {
    "INFO": 0.55,
    "WARNING": 0.25,
    "ERROR": 0.15,
    "CRITICAL": 0.05,
}

# Normal operating ranges per sensor
SENSOR_RANGES = {
    "laser_power_w": (1800, 2200),
    "temperature_c": (20, 35),
    "gas_pressure_psi": (140, 160),
    "beam_alignment_mm": (0.0, 0.05),
    "feed_rate_mm_min": (1800, 2400),
    "coolant_flow_lpm": (8.0, 12.0),
}

# ---------------------------------------------------------------------------
# Failure scenarios with correlated sensor drift + operator notes
# ---------------------------------------------------------------------------

FAILURE_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "thermal_runaway",
        "category": "THERMAL",
        "sensor_overrides": {
            "temperature_c": (55, 85),
            "laser_power_w": (2300, 2600),
            "coolant_flow_lpm": (3.0, 5.5),
        },
        "error_codes": ["E-201", "E-202", "E-210"],
        "notes": [
            "Coolant pump making grinding noise, flow rate dropping. Noticing heat marks on housing.",
            "Temp climbing fast. Tried cycling coolant — didn't help. Shutting down for inspection.",
            "Overtemp alarm triggered twice in 20 min. Chiller seems undersized for this job.",
            "Burned smell near coolant reservoir. Possible pump bearing failure.",
            "Parts coming out discolored — heat tint on SS316. Paused production.",
            "Temperature spiked to 78C during thick plate cut. Emergency stop activated.",
        ],
    },
    {
        "name": "beam_misalignment",
        "category": "OPTICAL",
        "sensor_overrides": {
            "beam_alignment_mm": (0.15, 0.45),
            "laser_power_w": (1500, 1750),
        },
        "error_codes": ["E-301", "E-302", "E-315"],
        "notes": [
            "Cut quality degraded — kerf width inconsistent on left side. Suspect mirror drift.",
            "Beam profiler shows asymmetric pattern. Need to recalibrate focusing optics.",
            "Noticing taper on cuts. Checked nozzle — clean. Likely alignment issue.",
            "Replaced nozzle but problem persists. Beam path needs full inspection.",
            "Edge quality failing QC on 40% of parts this batch. Alignment check overdue.",
            "Operator reports visible sparking pattern shifted. Requesting maintenance.",
        ],
    },
    {
        "name": "gas_system_failure",
        "category": "PNEUMATIC",
        "sensor_overrides": {
            "gas_pressure_psi": (80, 110),
            "feed_rate_mm_min": (1000, 1500),
        },
        "error_codes": ["E-401", "E-402", "E-410"],
        "notes": [
            "Assist gas pressure dropping intermittently. Changed regulator — still fluctuating.",
            "Oxide layer forming on cuts — classic low-pressure symptom. Checking supply lines.",
            "Heard hissing near gas manifold. Possible leak at fitting on line 3.",
            "Pressure gauge reads 95 psi but should be 150. Solenoid valve may be stuck.",
            "Switched to backup nitrogen tank. Primary might have bad regulator.",
            "Dross accumulation on underside of parts — insufficient gas flow for this thickness.",
        ],
    },
    {
        "name": "mechanical_wear",
        "category": "MECHANICAL",
        "sensor_overrides": {
            "feed_rate_mm_min": (800, 1400),
            "beam_alignment_mm": (0.08, 0.20),
        },
        "error_codes": ["E-501", "E-502", "E-520"],
        "notes": [
            "X-axis making clicking sound at high traverse speed. Possible linear guide wear.",
            "Positioning accuracy drifting — parts out of tolerance by 0.15mm on repeat cuts.",
            "Backlash noticeable on direction changes. Ball screw might need replacement.",
            "Vibration on Y-axis during rapid moves. Checked belt tension — within spec.",
            "Encoder error on Z-axis. Cleaned read head but intermittent faults continue.",
            "Gantry resonance at feed rates above 2000 mm/min. Limiting speed for now.",
        ],
    },
    {
        "name": "material_defect",
        "category": "MATERIAL",
        "sensor_overrides": {
            "laser_power_w": (2100, 2500),
            "feed_rate_mm_min": (1200, 1600),
        },
        "error_codes": ["E-601", "E-602"],
        "notes": [
            "Sheet from new supplier has inconsistent thickness — ranging 2.8 to 3.4mm on spec 3.0.",
            "Surface contamination on material — oil residue causing flare-ups during cutting.",
            "Rust spots on mild steel batch. Cleaning before cutting but slowing throughput.",
            "Material hardness varies across the sheet. Adaptive power not compensating enough.",
            "Protective film not peeling cleanly, leaving residue in cut zone.",
            "Wrong material loaded — AL5052 instead of AL6061. Caught after 12 parts.",
        ],
    },
    {
        "name": "electrical_fault",
        "category": "ELECTRICAL",
        "sensor_overrides": {
            "laser_power_w": (0, 800),
            "temperature_c": (15, 20),
        },
        "error_codes": ["E-701", "E-702", "E-710"],
        "notes": [
            "Laser source won't fire — power supply fault indicator lit. No output on oscilloscope.",
            "Intermittent power drops during cutting. UPS showing voltage sag events.",
            "Main contactor chattering. Electrical panel needs inspection.",
            "HMI froze during job — had to hard reboot. Lost part program in memory.",
            "Arc flash near junction box B. Isolated circuit. Need electrician ASAP.",
            "Servo drive faulting on axis 2. Error code points to overcurrent condition.",
        ],
    },
]

NORMAL_NOTES = [
    "Routine operation, no issues.",
    "All parameters nominal. Good cut quality.",
    "Shift handoff — machine running well. Nozzle replaced at start of shift.",
    "Completed batch of 200 parts. No rejects.",
    "Ran preventive maintenance checklist. All items green.",
    "New job setup. Test cuts look good.",
    "Calibration check passed — all axes within tolerance.",
    "Steady production. Material feeding cleanly.",
    "Minor adjustment to focus height for new material thickness. Running fine now.",
    "End of shift — machine in standby. Cleaned lens and checked gas levels.",
    "",
    "",
    "",
]

WARNING_NOTES = [
    "Nozzle wear detected — replacement scheduled for next shift.",
    "Lens showing slight contamination. Cleaned and monitoring.",
    "Coolant temperature trending up — 2C above baseline. Watching it.",
    "Feed rate auto-reduced by 5% — adaptive control compensating for material variation.",
    "Gas consumption higher than expected this batch. May need to adjust parameters.",
    "Slight vibration detected at high speed. Within acceptable limits for now.",
    "Filter pressure drop approaching service interval. Ordering replacement.",
]

# ---------------------------------------------------------------------------
# Realism settings (used when realistic=True)
# ---------------------------------------------------------------------------

# Failure types that share symptoms on a real machine. A fault in one often
# raises the other's alarms, and operators sometimes blame the wrong one.
RELATED_CATEGORIES = {
    "THERMAL": ["ELECTRICAL", "OPTICAL"],
    "OPTICAL": ["MECHANICAL", "THERMAL"],
    "PNEUMATIC": ["MATERIAL", "MECHANICAL"],
    "MECHANICAL": ["OPTICAL", "ELECTRICAL"],
    "MATERIAL": ["PNEUMATIC", "OPTICAL"],
    "ELECTRICAL": ["THERMAL", "MECHANICAL"],
}

# Alarms any failure type can raise (E-1xx family).
GENERIC_ERROR_CODES = ["E-100", "E-105", "E-110", "E-120"]

# Where a fault event's error code comes from. Must sum to 1.
ERROR_CODE_MIX = {"own": 0.35, "related": 0.20, "generic": 0.25, "missing": 0.20}

# Where a fault event's operator note comes from. Must sum to 1.
NOTE_MIX = {"own": 0.50, "related": 0.10, "vague": 0.20, "blank": 0.20}

VAGUE_FAULT_NOTES = [
    "Machine faulted mid-job. Called maintenance.",
    "Alarm on the HMI. Reset it and kept running.",
    "Stopped the job, waiting on a maintenance tech.",
    "Parts failing QC this batch, cause unknown.",
    "Same alarm as yesterday. Logged it.",
    "Machine acting up again. Restarted.",
    "Cut quality off. Paused production.",
]

# Chance that a sensor named in a fault's signature actually shows the fault
# in a given event. Not every event moves every sensor.
SENSOR_SHOWS_FAULT = 0.75

# Per-event fault strength (fraction of the full fault signature) for
# single fault events, before scaling by signal_strength.
FAULT_STRENGTH_RANGE = (0.2, 1.0)

# Gaussian measurement noise, as a fraction of each sensor's normal range width.
NOISE_FRACTION = 0.08

# Each machine's fixed calibration offset, up to this fraction of the range width.
MACHINE_BIAS_FRACTION = 0.15

# Day/night ambient swing on temperature, degrees C (peak at mid-afternoon).
AMBIENT_SWING_C = 4.0

# Material changes the power the job needs (reflective aluminium needs more).
MATERIAL_POWER_OFFSET_W = {
    "SS304": 0.0,
    "SS316": 50.0,
    "AL6061": 250.0,
    "AL5052": 200.0,
    "MILD_STEEL": -150.0,
    "TITANIUM_GR5": 150.0,
}

# Chance that a normal reading is a sensor glitch (a spike or a dropout).
GLITCH_PROBABILITY = 0.01

_SCENARIOS_BY_CATEGORY: dict[str, dict[str, Any]] = {s["category"]: s for s in FAILURE_SCENARIOS}


def _pick_severity() -> str:
    """Weighted random severity level."""
    return random.choices(
        list(SEVERITY_WEIGHTS.keys()),
        weights=list(SEVERITY_WEIGHTS.values()),
    )[0]


def _sensor_reading(
    name: str,
    overrides: dict | None = None,
    signal_strength: float = 1.0,
) -> float:
    """
    Generate a sensor value, optionally from an override (fault) range.

    `signal_strength` scales how far a fault reading moves from normal:
    1.0 draws straight from the fault range, 0.0 gives a normal reading,
    and values in between blend the two, so fault signatures overlap with
    normal operation and with each other.
    """
    if overrides and name in overrides:
        lo, hi = overrides[name]
        val = random.uniform(lo, hi)
        if signal_strength < 1.0:
            normal = random.uniform(*SENSOR_RANGES[name])
            val = normal + signal_strength * (val - normal)
    else:
        val = random.uniform(*SENSOR_RANGES[name])
    return round(val, 2) if "alignment" in name or "coolant" in name else round(val, 1)


def _pick(mix: dict) -> str:
    """Weighted random key from a {key: weight} dict."""
    return random.choices(list(mix), weights=list(mix.values()))[0]


def _make_context() -> dict:
    """Per-dataset realism state: each machine's fixed sensor offsets."""
    width = {k: hi - lo for k, (lo, hi) in SENSOR_RANGES.items()}
    bias = {
        m: {k: random.uniform(-1, 1) * MACHINE_BIAS_FRACTION * width[k] for k in SENSOR_RANGES}
        for m in MACHINES
    }
    return {"width": width, "bias": bias}


def _realistic_reading(
    name: str,
    ctx: dict,
    machine: str,
    material: str,
    timestamp: datetime,
    overrides: dict | None,
    strength: float,
) -> float:
    """
    A sensor value with machine offset, material and ambient effects, noise
    and the occasional glitch. A fault moves the reading `strength` of the way
    toward its fault range, and only in some events.
    """
    lo, hi = SENSOR_RANGES[name]
    width = ctx["width"][name]
    val = random.uniform(lo, hi) + ctx["bias"][machine][name]
    if name == "laser_power_w":
        val += MATERIAL_POWER_OFFSET_W.get(material, 0.0)
    elif name == "temperature_c":
        hour = timestamp.hour + timestamp.minute / 60
        val += AMBIENT_SWING_C * math.sin(2 * math.pi * (hour - 9) / 24)

    if overrides and name in overrides and random.random() < SENSOR_SHOWS_FAULT:
        flo, fhi = overrides[name]
        val += strength * (random.uniform(flo, fhi) - val)
    elif random.random() < GLITCH_PROBABILITY:
        if random.random() < 0.5:
            val = 0.0  # dropout
        else:
            val += random.choice([-1, 1]) * random.uniform(2, 4) * width  # spike

    val = max(0.0, val + random.gauss(0, NOISE_FRACTION * width))
    return round(val, 2) if "alignment" in name or "coolant" in name else round(val, 1)


def _realistic_code(scenario: dict) -> str:
    """Error code for a fault event: own, related type's, generic or none."""
    source = _pick(ERROR_CODE_MIX)
    if source == "own":
        return random.choice(scenario["error_codes"])
    if source == "related":
        other = _SCENARIOS_BY_CATEGORY[random.choice(RELATED_CATEGORIES[scenario["category"]])]
        return random.choice(other["error_codes"])
    if source == "generic":
        return random.choice(GENERIC_ERROR_CODES)
    return ""


def _realistic_note(scenario: dict) -> str:
    """Operator note for a fault event: on point, a wrong guess, vague or blank."""
    source = _pick(NOTE_MIX)
    if source == "own":
        return random.choice(scenario["notes"])
    if source == "related":
        other = _SCENARIOS_BY_CATEGORY[random.choice(RELATED_CATEGORIES[scenario["category"]])]
        return random.choice(other["notes"])
    if source == "vague":
        return random.choice(VAGUE_FAULT_NOTES)
    return ""


def _generate_entry(
    timestamp: datetime,
    force_scenario: dict | None = None,
    signal_strength: float = 1.0,
    ctx: dict | None = None,
    fault_strength: float | None = None,
) -> dict:
    """
    Generate a single log entry.

    With `ctx` (from _make_context) the entry is realistic; without it, the
    entry follows the legacy rules exactly. `fault_strength` overrides the
    per-event fault strength in realistic mode (used for bursts).
    """
    severity = _pick_severity()
    machine = random.choice(MACHINES)
    operator = random.choice(OPERATORS)
    material = random.choice(MATERIALS)
    shift = random.choice(SHIFTS)

    scenario = None
    error_code = ""
    note = ""
    overrides = None

    if force_scenario:
        scenario = force_scenario
    elif severity in ("ERROR", "CRITICAL"):
        scenario = random.choice(FAILURE_SCENARIOS)

    if scenario:
        overrides = scenario["sensor_overrides"]
        if ctx is None:
            error_code = random.choice(scenario["error_codes"])
            note = random.choice(scenario["notes"])
        else:
            error_code = _realistic_code(scenario)
            note = _realistic_note(scenario)
        if severity == "INFO":
            severity = "ERROR"
    elif severity == "WARNING":
        note = random.choice(WARNING_NOTES)
    else:
        note = random.choice(NORMAL_NOTES)

    if ctx is None:

        def reading(name):
            return _sensor_reading(name, overrides, signal_strength)
    else:
        if fault_strength is None:
            fault_strength = signal_strength * random.uniform(*FAULT_STRENGTH_RANGE)

        def reading(name):
            return _realistic_reading(
                name, ctx, machine, material, timestamp, overrides, fault_strength
            )

    return {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "machine_id": machine,
        "operator": operator,
        "shift": shift,
        "material": material,
        "severity": severity,
        "error_code": error_code,
        "failure_category": scenario["category"] if scenario else "",
        "laser_power_w": reading("laser_power_w"),
        "temperature_c": reading("temperature_c"),
        "gas_pressure_psi": reading("gas_pressure_psi"),
        "beam_alignment_mm": reading("beam_alignment_mm"),
        "feed_rate_mm_min": reading("feed_rate_mm_min"),
        "coolant_flow_lpm": reading("coolant_flow_lpm"),
        "operator_notes": note,
    }


def _generate_correlated_burst(
    start: datetime,
    signal_strength: float = 1.0,
    ctx: dict | None = None,
) -> list[dict]:
    """
    Generate a correlated failure burst: 3-6 entries from the same scenario
    over 10–60 minutes, simulating a developing problem. In realistic mode the
    fault gets stronger over the burst, from about 30% to full strength.
    """
    scenario = random.choice(FAILURE_SCENARIOS)
    count = random.randint(3, 6)
    entries: list[dict[str, Any]] = []
    ts = start
    severities = ["WARNING"] + ["ERROR"] * (count - 2) + ["CRITICAL"]
    for i in range(count):
        strength = None
        if ctx is not None:
            ramp = 0.3 + 0.7 * i / (count - 1)
            strength = signal_strength * min(1.0, ramp * random.uniform(0.8, 1.2))
        entry = _generate_entry(
            ts,
            force_scenario=scenario,
            signal_strength=signal_strength,
            ctx=ctx,
            fault_strength=strength,
        )
        entry["severity"] = severities[min(i, len(severities) - 1)]
        entry["machine_id"] = entries[0]["machine_id"] if entries else entry["machine_id"]
        entries.append(entry)
        ts += timedelta(minutes=random.randint(3, 15))
    return entries


def generate_logs(
    num_entries: int = 2000,
    start_date: str = "2025-01-01",
    burst_probability: float = 0.03,
    seed: int = 42,
    signal_strength: float = 1.0,
    realistic: bool = True,
) -> list[dict]:
    """
    Generate a full dataset of synthetic manufacturing logs.

    Args:
        num_entries: Approximate number of log entries to generate.
        start_date: Start date for the log timeline.
        burst_probability: Probability of a correlated failure burst at each step.
        seed: Random seed for reproducibility.
        signal_strength: How strongly faults show in the sensors, 0 to 1.
            Lower values blend fault readings toward normal for a harder
            benchmark.
        realistic: True (default) shares error codes between failure types,
            varies fault strength per event, adds machine offsets, ambient
            swing, noise and glitches, and makes operator notes less reliable.
            False reproduces the older, easy datasets exactly for a given
            seed and signal_strength.

    Returns:
        List of log entry dictionaries, sorted by timestamp.
    """
    if not 0.0 <= signal_strength <= 1.0:
        raise ValueError(f"signal_strength must be between 0 and 1, got {signal_strength}")
    random.seed(seed)
    ctx = _make_context() if realistic else None
    entries: list[dict[str, Any]] = []
    ts = datetime.strptime(start_date, "%Y-%m-%d")

    while len(entries) < num_entries:
        if random.random() < burst_probability:
            burst = _generate_correlated_burst(ts, signal_strength, ctx)
            entries.extend(burst)
            ts = datetime.strptime(burst[-1]["timestamp"], "%Y-%m-%d %H:%M:%S")
        else:
            entries.append(_generate_entry(ts, signal_strength=signal_strength, ctx=ctx))

        # Advance 5–30 minutes between independent entries
        ts += timedelta(minutes=random.randint(5, 30))

    entries.sort(key=lambda e: e["timestamp"])
    return entries[:num_entries]


def save_logs(entries: list[dict], path: str | Path) -> Path:
    """Write log entries to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(entries[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(entries)
    print(f"Generated {len(entries)} log entries → {path}")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic manufacturing logs")
    parser.add_argument("-n", "--num-entries", type=int, default=2000, help="Number of entries")
    parser.add_argument(
        "-o", "--output", type=str, default="data/sample_logs.csv", help="Output path"
    )
    parser.add_argument("--start-date", type=str, default="2025-01-01", help="Start date")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--signal",
        type=float,
        default=1.0,
        help="Fault signal strength in the sensors, 0 to 1 (default 1.0)",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Old easy data: each error code family maps to one failure type",
    )
    args = parser.parse_args()

    logs = generate_logs(
        num_entries=args.num_entries,
        start_date=args.start_date,
        seed=args.seed,
        signal_strength=args.signal,
        realistic=not args.legacy,
    )
    save_logs(logs, args.output)
