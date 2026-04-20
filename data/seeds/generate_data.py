"""
Synthetic manufacturing data generator.

Produces three data sources that mirror a real regulated-manufacturing environment:
  1. Service Notes  — plain-text files simulating OCR'd PDF maintenance reports.
  2. Quality Complaints — CSV records of defect observations per shift.
  3. Sensor Logs    — JSON time-series of machine telemetry with injected anomalies.

Run:
    python -m data.seeds.generate_data
"""

import json
import random
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from config.settings import (
    BRONZE_QUALITY_COMPLAINTS,
    BRONZE_SENSOR_LOGS,
    BRONZE_SERVICE_NOTES,
    ensure_directories,
)

random.seed(42)

# ── Domain constants ──────────────────────────────────────────────────────────
PLANTS = ["Plant 4"]
LINES = ["Line-A", "Line-B", "Line-C"]
MACHINES = {
    "Line-A": ["MDU-A01", "CVB-A02", "WLD-A03"],
    "Line-B": ["MDU-B01", "CVB-B02", "STA-B03"],
    "Line-C": ["MDU-C01", "PRS-C02", "RBT-C03"],
}
MACHINE_IDS = [m for ms in MACHINES.values() for m in ms]

DEFECT_TYPES = [
    "Surface Finish",
    "Dimensional Variance",
    "Weld Porosity",
    "Coating Delamination",
    "Alignment Fault",
    "Burr Formation",
]

TECHNICIANS = [
    ("J. Rivera", "JR-4471"),
    ("M. Chen", "MC-3892"),
    ("A. Patel", "AP-5012"),
    ("K. Okonkwo", "KO-6234"),
    ("S. Müller", "SM-7801"),
]

BASE_DATE = datetime(2026, 3, 22)  # 30 days before reference date


# ── 1. Service Notes (simulated OCR'd PDF text) ───────────────────────────────
SERVICE_NOTE_TEMPLATES = [
    {
        "sn_id": "SN-2026-0401-001",
        "date": "2026-04-01",
        "machine": "MDU-A01",
        "line": "Line-A",
        "tech": ("J. Rivera", "JR-4471"),
        "title": "Motor Drive Unit Overheating — Preventive Inspection",
        "body": """\
Inspection triggered by elevated thermal readings on MDU-A01 flagged by the SCADA
system at 14:22 on 2026-03-31.  Ambient temperature in bay was 28°C (within spec).

FINDINGS:
- Cooling fan CF-7 showing reduced RPM (1,840 vs nominal 2,200).  Belt worn.
- Thermal paste on heatsink HS-3 degraded; compound partially dried out.
- Internal duct partially blocked by metal swarf accumulation (~30% blockage).
- Motor winding temperature recorded at 92°C peak (alarm threshold: 85°C).

ACTIONS TAKEN:
- Replaced cooling fan CF-7 (Part No. FN-2200-A, Lot 2026-03-14).
- Re-applied thermal compound (Dow TC-5026, Batch B-441).
- Cleared duct and fitted additional swarf guard (SG-003).
- Performed 30-minute run-in at 60% load — peak winding temp: 74°C. PASS.

PARTS USED: FN-2200-A (1 unit), TC-5026 (50 g), SG-003 (1 unit).
NEXT SERVICE DUE: 2026-07-01 or 500 operating hours, whichever is earlier.
RISK ASSESSMENT: Medium.  Overheating directly correlated with surface-finish
defects observed on 2026-03-29 and 2026-03-30 (ref QC-2026-0329-014).""",
    },
    {
        "sn_id": "SN-2026-0405-002",
        "date": "2026-04-05",
        "machine": "CVB-A02",
        "line": "Line-A",
        "tech": ("M. Chen", "MC-3892"),
        "title": "Conveyor Belt Vibration Anomaly Investigation",
        "body": """\
Work order raised following operator report of excessive lateral vibration on
conveyor belt CVB-A02 during night shift 2026-04-04 (21:15–05:00).

FINDINGS:
- Drive roller bearing DR-B04 showing advanced pitting wear.  BPFO signature
  detected in vibration spectrum (f = 87 Hz).
- Alignment offset measured at 1.8 mm (tolerance: ≤ 0.5 mm).
- Belt tension recorded at 2.1 kN (nominal range 2.8–3.2 kN) — underdone.
- Three weld-seam separation events recorded in QMS over the prior week,
  all on parts processed after 21:00 — consistent with vibration-induced
  misregistration during clamping phase.

ACTIONS TAKEN:
- Replaced bearing DR-B04 (SKF 6308-2RS, Batch K-2026).
- Re-aligned roller assembly using laser tool; offset reduced to 0.2 mm.
- Tensioned belt to 3.0 kN using hydraulic tensioner.
- Performed full-speed run; vibration reduced from 4.2 mm/s to 0.6 mm/s RMS.

ROOT CAUSE (preliminary): Bearing wear amplified vibration, causing positional
drift during clamping.  Recommend increasing bearing inspection cadence from
quarterly to monthly on all conveyor assets.""",
    },
    {
        "sn_id": "SN-2026-0408-003",
        "date": "2026-04-08",
        "machine": "MDU-B01",
        "line": "Line-B",
        "tech": ("A. Patel", "AP-5012"),
        "title": "Coolant System Blockage — Emergency Repair",
        "body": """\
EMERGENCY work order raised at 03:47 on 2026-04-08 following automatic line
shutdown triggered by coolant-pressure low alarm (< 0.8 bar) on MDU-B01.

FINDINGS:
- Primary coolant filter CF-P1 completely blocked (differential pressure
  2.4 bar; replacement threshold 0.5 bar).  Filter not changed per schedule —
  last recorded change was 2025-11-12 (scheduled 6-month interval overdue).
- Secondary bypass valve stuck closed due to corrosion on actuator stem.
- Coolant reservoir depleted to 18% capacity (minimum safe level: 30%).
- Without adequate cooling, spindle motor reached 108°C (hard shutdown at 105°C).
- Post-incident inspection: two workpieces from the preceding shift showed
  dimensional variance in bore diameter (+0.14 mm out of ±0.05 mm tolerance).

ACTIONS TAKEN:
- Replaced coolant filter CF-P1 (Part No. CFP-150, Lot CF-2026-02).
- Freed and lubricated bypass valve actuator; valve confirmed operational.
- Topped up coolant reservoir with Castrol Hysol X (20 L, Batch: CX-0218).
- Re-ran spindle self-test — temperatures nominal after 15-minute warm-up.

CORRECTIVE ACTIONS (systemic):
1. Maintenance schedule updated: CF-P1 filter change interval reduced to 3 months.
2. Coolant level sensor added to SCADA dashboard for shift supervisor visibility.
3. CAPA-2026-0408-01 raised to investigate why PM was overdue.""",
    },
    {
        "sn_id": "SN-2026-0412-004",
        "date": "2026-04-12",
        "machine": "WLD-A03",
        "line": "Line-A",
        "tech": ("K. Okonkwo", "KO-6234"),
        "title": "Weld Station Porosity Fault — Wire Feed Investigation",
        "body": """\
Quality hold placed on 47 assemblies produced on 2026-04-11 (Day Shift) after
in-process inspection identified weld porosity exceeding AWS D1.1 Class B limits.
Porosity rate: 9.8% of weld cross-section (limit: 2%).

FINDINGS:
- Wire feed speed fluctuating ±18% around setpoint (nominal ±2% tolerance).
  Fault traced to worn wire-feed roller grove (part WFR-06).
- Shielding gas flow rate measured at 11 L/min (setpoint: 16–18 L/min).
  Gas solenoid valve GS-V2 actuating sluggishly; response time 280 ms (spec ≤ 80 ms).
- Ambient humidity in weld bay: 74% RH (max recommended: 60% RH).  Dehumidifier
  DH-02 offline for maintenance on 2026-04-10 and 2026-04-11.

ACTIONS TAKEN:
- Replaced wire-feed roller WFR-06 (Part No. WFR-06-STD, Lot 2026-04).
- Replaced gas solenoid valve GS-V2.  Response time post-replacement: 45 ms.
- DH-02 dehumidifier returned to service; humidity reduced to 52% RH within 4 hours.
- 47 affected assemblies quarantined (tag HOLD-2026-0412-WLD) for rework/scrap decision.

CONTRIBUTING FACTORS: Multiple simultaneous issues (mechanical, pneumatic, environmental)
created conditions for significant porosity.  Single-point-of-failure risk in
shielding gas supply identified — recommend redundant solenoid installation.""",
    },
    {
        "sn_id": "SN-2026-0415-005",
        "date": "2026-04-15",
        "machine": "STA-B03",
        "line": "Line-B",
        "tech": ("S. Müller", "SM-7801"),
        "title": "Stamping Press Alignment Drift — Periodic Calibration",
        "body": """\
Scheduled 90-day calibration of stamping press STA-B03.  Inspection also covers
corrective follow-up for alignment-fault defects reported week of 2026-04-07.

FINDINGS:
- Die alignment measured at +0.22 mm lateral, +0.09 mm vertical (tolerance ±0.10 mm).
  Lateral drift attributable to loose left-side guide plate retaining bolts (3 of 8
  bolts at 60% torque spec — likely vibration-induced loosening).
- Hydraulic pressure at top-dead-centre: 182 bar (setpoint 195 ± 5 bar).
  Pressure relief valve PRV-4 chattering — seat erosion confirmed on inspection.
- Part ejector spring EJS-2 fatigue cracking noted; recommended for replacement
  at next opportunity.

ACTIONS TAKEN:
- Retorqued all 8 guide plate bolts to 92 Nm; applied Loctite 243 thread-locker.
- Replaced pressure relief valve PRV-4 (Part No. PRV-195-HYD, Lot HY-2026-Q1).
- Hydraulic pressure re-tested: 196 bar. PASS.
- EJS-2 spring noted in next planned maintenance (NLT 2026-05-01).
- Calibration certificate CRT-STA-B03-2026-0415 issued.

QUALITY IMPACT: Corrected alignment directly addresses 34 alignment-fault defects
(QC refs QC-2026-0407 to QC-2026-0413) that represented a 6.1% defect rate
on Line-B stamped components — above the 3% KPI threshold.""",
    },
]


def generate_service_notes(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for note in SERVICE_NOTE_TEMPLATES:
        tech_name, tech_id = note["tech"]
        content = textwrap.dedent(f"""\
            ================================================================================
            SERVICE NOTE: {note['sn_id']}
            ================================================================================
            Date        : {note['date']}
            Plant       : Plant 4
            Line        : {note['line']}
            Machine ID  : {note['machine']}
            Technician  : {tech_name} (ID: {tech_id})
            Title       : {note['title']}
            ================================================================================

            {textwrap.dedent(note['body'])}

            ================================================================================
            SIGNATURE: {tech_name} — {tech_id}          Date signed: {note['date']}
            ================================================================================
        """)
        fname = output_dir / f"{note['sn_id']}.txt"
        fname.write_text(content, encoding="utf-8")
    print(f"  [bronze] Service notes written: {len(SERVICE_NOTE_TEMPLATES)} files -> {output_dir}")


# ── 2. Quality Complaints (CSV) ────────────────────────────────────────────────
def generate_quality_complaints(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    complaint_id = 1

    for day_offset in range(30):
        date = BASE_DATE + timedelta(days=day_offset)
        date_str = date.strftime("%Y-%m-%d")

        for line, machines in MACHINES.items():
            for shift in ["Day", "Night"]:
                machine = random.choice(machines)

                # Inject anomaly spike: Line-A around day 9-10 (Apr 01-02), Line-B around day 16-18
                base_defects = random.randint(2, 8)

                if line == "Line-A" and 9 <= day_offset <= 12:
                    # Overheating period — surface finish defects spike
                    base_defects = random.randint(18, 35) if shift == "Night" else random.randint(10, 22)
                    defect_type = "Surface Finish"
                elif line == "Line-A" and 13 <= day_offset <= 16:
                    # Vibration anomaly period
                    base_defects = random.randint(12, 20)
                    defect_type = "Weld Porosity"
                elif line == "Line-B" and 17 <= day_offset <= 19:
                    # Coolant blockage
                    base_defects = random.randint(20, 40) if shift == "Night" else random.randint(8, 15)
                    defect_type = "Dimensional Variance"
                elif line == "Line-B" and 25 <= day_offset <= 28:
                    # Alignment drift
                    base_defects = random.randint(15, 25)
                    defect_type = "Alignment Fault"
                else:
                    defect_type = random.choice(DEFECT_TYPES)

                rows.append(
                    {
                        "complaint_id": f"QC-{date_str}-{complaint_id:04d}",
                        "date": date_str,
                        "shift": shift,
                        "plant": "Plant 4",
                        "line": line,
                        "machine_id": machine,
                        "defect_type": defect_type,
                        "defect_count": base_defects,
                        "total_inspected": random.randint(200, 400),
                        "inspector": random.choice(["QI-001", "QI-002", "QI-003"]),
                        "notes": (
                            "Elevated defect rate — linked to maintenance event"
                            if base_defects > 15
                            else ""
                        ),
                    }
                )
                complaint_id += 1

    df = pd.DataFrame(rows)
    out_file = output_dir / "quality_complaints_2026_Q1Q2.csv"
    df.to_csv(out_file, index=False)
    print(f"  [bronze] Quality complaints written: {len(df)} rows -> {out_file}")


# ── 3. Sensor Logs (JSON) ─────────────────────────────────────────────────────
SENSOR_PROFILES = {
    "MDU-A01": {
        "temperature_C": (65.0, 5.0, 85.0),   # (mean, std, alarm_threshold)
        "vibration_mm_s": (0.8, 0.15, 3.5),
        "current_A": (22.0, 1.5, 30.0),
    },
    "CVB-A02": {
        "vibration_mm_s": (0.5, 0.1, 3.0),
        "belt_tension_kN": (3.0, 0.1, None),
        "speed_rpm": (1450, 20, None),
    },
    "WLD-A03": {
        "wire_feed_speed_mm_s": (120.0, 3.0, None),
        "shielding_gas_l_min": (17.0, 0.5, None),
        "arc_voltage_V": (22.5, 0.3, None),
    },
    "MDU-B01": {
        "temperature_C": (62.0, 4.0, 85.0),
        "coolant_pressure_bar": (2.8, 0.1, None),
        "vibration_mm_s": (0.7, 0.12, 3.5),
    },
    "CVB-B02": {
        "vibration_mm_s": (0.6, 0.1, 3.0),
        "belt_tension_kN": (3.1, 0.08, None),
        "speed_rpm": (1420, 15, None),
    },
    "STA-B03": {
        "hydraulic_pressure_bar": (195.0, 3.0, None),
        "alignment_offset_mm": (0.05, 0.02, 0.10),
        "cycle_time_s": (4.2, 0.1, None),
    },
    "MDU-C01": {
        "temperature_C": (63.0, 4.5, 85.0),
        "vibration_mm_s": (0.75, 0.12, 3.5),
        "current_A": (21.0, 1.2, 30.0),
    },
    "PRS-C02": {
        "pressure_bar": (8.5, 0.3, 12.0),
        "flow_rate_l_min": (24.0, 1.0, None),
        "temperature_C": (45.0, 3.0, 70.0),
    },
    "RBT-C03": {
        "joint_torque_Nm": (45.0, 3.0, None),
        "position_error_mm": (0.08, 0.02, 0.5),
        "cycle_time_s": (3.8, 0.05, None),
    },
}

# Anomaly injection windows (day_offset_start, day_offset_end, machine_id, sensor, multiplier)
ANOMALY_INJECTIONS = [
    (9, 12, "MDU-A01", "temperature_C", 1.35),       # Overheating event
    (13, 16, "CVB-A02", "vibration_mm_s", 5.0),       # Bearing vibration
    (21, 22, "MDU-B01", "coolant_pressure_bar", 0.25), # Coolant pressure drop
    (17, 19, "MDU-B01", "temperature_C", 1.45),        # Temp spike from coolant loss
    (25, 28, "STA-B03", "alignment_offset_mm", 3.5),   # Alignment drift
    (21, 23, "WLD-A03", "wire_feed_speed_mm_s", 1.3),  # Wire feed fluctuation
]


def _apply_anomaly_multiplier(
    day_offset: int, machine: str, sensor: str, value: float
) -> float:
    for start, end, m, s, mult in ANOMALY_INJECTIONS:
        if start <= day_offset <= end and machine == m and sensor == s:
            return value * mult
    return value


def generate_sensor_logs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    for day_offset in range(30):
        date = BASE_DATE + timedelta(days=day_offset)
        # Four readings per day per sensor (every 6 hours)
        for hour in [0, 6, 12, 18]:
            ts = datetime(date.year, date.month, date.day, hour, 0, 0)
            ts_str = ts.isoformat() + "Z"

            for machine_id, sensors in SENSOR_PROFILES.items():
                line = next(
                    (ln for ln, ms in MACHINES.items() if machine_id in ms), "Unknown"
                )
                for sensor_name, params in sensors.items():
                    mean, std, *_ = params
                    raw_value = round(random.gauss(mean, std), 3)
                    value = _apply_anomaly_multiplier(day_offset, machine_id, sensor_name, raw_value)
                    # Clamp to physically plausible non-negative
                    value = max(0.0, round(value, 3))

                    all_records.append(
                        {
                            "timestamp": ts_str,
                            "machine_id": machine_id,
                            "line": line,
                            "plant": "Plant 4",
                            "sensor": sensor_name,
                            "value": value,
                        }
                    )

    out_file = output_dir / "sensor_logs_2026_Q1Q2.json"
    out_file.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"  [bronze] Sensor logs written: {len(all_records)} records -> {out_file}")


# ── Entrypoint ────────────────────────────────────────────────────────────────
def main() -> None:
    ensure_directories()
    print("\nGenerating synthetic manufacturing data...")
    generate_service_notes(BRONZE_SERVICE_NOTES)
    generate_quality_complaints(BRONZE_QUALITY_COMPLAINTS)
    generate_sensor_logs(BRONZE_SENSOR_LOGS)
    print("\nDone. Bronze layer populated.\n")


if __name__ == "__main__":
    main()
