"""Recompute every number in evals.json from the official CSV, without using the app.

Run: python scripts/verify_evals.py [path/to/robot_runs.csv]

Only the csv module and plain loops are used, on purpose: a bug in tools.py or in our use
of pandas cannot also be hiding in this check. It exits with status 1 on any mismatch.
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_SHA256 = "c62e96d6227966f502f47b1bd8ff4823c8c083a097f09ffcf2f3e88e941763d9"
NITROGEN, DISTANCE, BATTERY = "nitrogen_applied_l", "distance_m", "battery_pct"

csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "robot_runs.csv"
rows = list(csv.DictReader(csv_path.read_text().splitlines()))


def select(robot=None, day=None, state=None, field=None):
    return [r for r in rows if (robot is None or r["robot_id"] == robot) and (day is None or r["ts"].startswith(day))
            and (state is None or r["state"] == state) and (field is None or r["field"] == field)]


def known(selected, column):
    return [float(r[column]) for r in selected if r[column] != ""]


def ranking(key, day=None, state=None, measure=lambda selected: sum(known(selected, NITROGEN))):
    """[(value, name), ...] largest first, one entry per robot or field."""
    names = sorted({r[key] for r in rows})
    filters = {"robot_id": "robot", "field": "field"}[key]
    return sorted(((measure(select(day=day, state=state, **{filters: n})), n) for n in names), reverse=True)


def duration(row_count):
    return f"{row_count * 5 // 60} h {row_count * 5 % 60} min"


def fault_starts(robot):
    """A fault row starts an episode unless the same robot was also in fault five minutes earlier."""
    times = {datetime.fromisoformat(r["ts"]) for r in select(robot, state="fault")}
    return [t for t in sorted(times) if t - timedelta(minutes=5) not in times]


def litres_per_km(robot, skip_blank_distance=False):
    selected = [r for r in select(robot) if not (skip_blank_distance and r[DISTANCE] == "")]
    return sum(known(selected, NITROGEN)) / (sum(known(selected, DISTANCE)) / 1000)


robots = sorted({r["robot_id"] for r in rows})
june_14, june_15 = ranking("robot_id", "2026-06-14"), ranking("robot_id", "2026-06-15")
fields = ranking("field")
battery = known(select("MR-04", "2026-06-15"), BATTERY)
mr03_faults = fault_starts("MR-03")
mr06_metres = sum(known(select("MR-06", "2026-06-16"), DISTANCE))
headers = set(rows[0])

# One list per case in evals.json, in the same order: texts its "expected" must contain.
FACTS = [
    [june_15[0][1], f"{june_15[0][0]:.2f} L"],
    [f"{sum(known(select('MR-02', '2026-06-16'), NITROGEN)):.2f} L"],
    [f"{mr06_metres / 1000:.2f} km", f"{mr06_metres:,.0f} m"],
    [f"{sum(battery) / len(battery):.1f}%"],
    [duration(len(select("MR-01", "2026-06-15", "charging")))],
    [f"{len(mr03_faults)} faults"] + [f"{t:%B} {t.day} at {t:%H:%M}" for t in mr03_faults],
    [r for r in robots if not select(r, state="fault")],
    [f"{litres_per_km('MR-01'):.2f}", f"{litres_per_km('MR-05'):.2f}",
     f"{litres_per_km('MR-05', skip_blank_distance=True):.2f}", "MR-05 is higher"],
    [f"{fields[0][1]} received the most: {fields[0][0]:.2f} L", *(f"{name}: {value:.2f} L" for value, name in fields[1:])],
    ["no data", rows[0]["ts"][:10], rows[-1]["ts"][:10]],
    ["not in the data"],
    ["not in the data"],
    [june_14[0][1], f"{june_14[0][0]:.2f} L"],
    [duration(len(select("MR-04", "2026-06-15", "charging")))],
]


def main():
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    print(f"{csv_path.name}: {len(rows)} rows, sha256 {digest}")
    if digest != OFFICIAL_SHA256:
        print("WARNING: this is not the official file that evals.json was written for.")

    # Assumptions the expected answers rely on
    assert june_15[0][0] - june_15[1][0] > 0.01 and june_14[0][0] - june_14[1][0] > 0.01, "tie for first place"
    assert len({(r["robot_id"], r["ts"]) for r in rows}) == len(rows), "duplicate rows"
    assert not select(day="2026-06-20"), "June 20 has data"
    assert not any(word in name for name in headers for word in ("weather", "yield")), "unanswerable case is answerable"
    assert litres_per_km("MR-05") > litres_per_km("MR-01")

    cases = json.loads((ROOT / "evals.json").read_text())
    assert len(cases) == len(FACTS), f"{len(cases)} cases but {len(FACTS)} fact lists"
    mismatches = 0
    for number, (case, facts) in enumerate(zip(cases, FACTS), start=1):
        missing = [fact for fact in facts if fact not in case["expected"]]
        mismatches += bool(missing)
        print(f"{'MISMATCH' if missing else 'ok':8} {number:2} {case['messages'][-1]['content']}\n"
              f"            computed: {facts}\n            expected: {case['expected']}")
    print(f"\n{len(cases) - mismatches}/{len(cases)} expected answers match the CSV.")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
