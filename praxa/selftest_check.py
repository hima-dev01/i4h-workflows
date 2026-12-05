"""Grades the CSV log of a scripted ``selftest`` or ``stress`` run. No simulator imports.

Each check reads the log the way a reviewer would. For the selftest: was the force zero in
the air, did the probe settle on the target, did it stay in the band while steered, did the
dial move the force, did the hard cap trip and lift the probe, and did the probe stay up
until re-engaged. For the stress run: did the probe stay on course and under the hard cap
while steered at the firmest dial settings.

    arena/.venv/bin/python -m praxa.selftest_check runs/praxa_selftest/<stamp>/force_log.csv
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import dataclass
from typing import Any

from praxa.pressure_controller import PressureConfig
from praxa.run_log import load_rows
from praxa.scripts import APPROACH_ALLOWANCE_S, SELFTEST, STRESS

Row = dict[str, Any]

#: How close the settled force must be to the dial setting [N].
HOLD_TOLERANCE_N = 0.3
#: Share of steering steps that must be inside the band.
STEER_IN_BAND_SHARE = 0.9
#: Share of the commanded sideways distance the probe must cover. A reversal costs about 0.4 s
#: of a segment, which is a quarter of the shortest one.
STEER_DISTANCE_SHARE = 0.5
#: Lift after a trip that counts as retracted [m].
RETRACTED_M = 0.03
#: Stress run: how far the force may stray from the dial setting while steered [N], and the
#: share of steering steps that must stay within it.
STRESS_TOLERANCE_N = 3.0
STRESS_SHARE = 0.9
#: Stress run: sideways movement allowed across the steered direction during one sweep [m].
STRESS_SIDE_SLIP_M = 0.010
#: Speed the scripts' steering segments command [m/s].
STEER_SPEED_MPS = 0.03


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _tail(part: list[Row], seconds: float) -> list[Row]:
    if not part:
        return []
    end = part[-1]["time_s"]
    return [row for row in part if row["time_s"] > end - seconds]


def _complete(rows: list[Row], script: tuple) -> Check:
    expected = [part.name for part in script]
    seen = [name for name in expected if any(row["segment"] == name for row in rows)]
    times = [row["time_s"] for row in rows]
    increasing = all(later > earlier for earlier, later in zip(times, times[1:], strict=False))
    return Check(
        "log is complete",
        seen == expected and increasing and len(rows) > 0,
        f"{len(rows)} rows, {len(seen)}/{len(expected)} script segments, time increasing: {increasing}",
    )


def _travel(rows: list[Row], script: tuple) -> list[tuple[str, float, float, float]]:
    """Per steering segment: name, distance covered along the steered direction, distance
    commanded, and the largest movement across it [m]."""
    moved = []
    for part in script:
        if not (part.steer_x or part.steer_y):
            continue
        part_rows = [row for row in rows if row["segment"] == part.name]
        along, across, sign = (
            ("probe_x_m", "probe_y_m", part.steer_x) if part.steer_x else ("probe_y_m", "probe_x_m", part.steer_y)
        )
        travelled = (part_rows[-1][along] - part_rows[0][along]) * sign
        slip = max(abs(row[across] - part_rows[0][across]) for row in part_rows)
        moved.append((part.name, travelled, STEER_SPEED_MPS * part.duration_s, slip))
    return moved


def grade(rows: list[Row], cfg: PressureConfig | None = None) -> list[Check]:
    """Every check of the selftest script against ``rows``."""
    cfg = cfg or PressureConfig()
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(Check(name, bool(passed), detail))

    def segment(*names: str) -> list[Row]:
        return [row for row in rows if row["segment"] in names]

    tail = _tail

    def settled(name: str, target: float, seconds: float = 1.0) -> tuple[bool, str]:
        part = tail(segment(name), seconds)
        if not part:
            return False, "no rows"
        mean = statistics.fmean(row["force_n"] for row in part)
        dial = part[-1]["target_force_n"]
        ok = abs(mean - target) <= HOLD_TOLERANCE_N and abs(dial - target) < 1e-6
        return ok, f"dial {dial:.1f} N, force {mean:.2f} N over the last {seconds:g} s"

    checks.append(_complete(rows, SELFTEST))
    if not checks[-1].passed:
        # Nothing below can be judged on a log that stops short.
        return checks

    approach = [row for row in rows if row["mode"] == "APPROACH"]
    air_max = max((row["force_n"] for row in approach), default=float("nan"))
    add(
        "force reads zero in the air", bool(approach) and air_max < 0.05, f"largest during the approach {air_max:.3f} N"
    )
    add(
        "probe reaches the phantom in time",
        bool(approach) and approach[-1]["time_s"] < APPROACH_ALLOWANCE_S,
        f"approach took {approach[-1]['time_s'] if approach else float('nan'):.1f} s of {APPROACH_ALLOWANCE_S:g} s",
    )

    touchdown = segment("touchdown")
    landing = max(row["force_n"] for row in touchdown)
    landing_peak = max(row["force_peak_n"] for row in touchdown)
    add(
        "touchdown stays inside the band",
        landing <= cfg.band_high_n and landing_peak < cfg.hard_cap_n,
        f"largest step force {landing:.2f} N, largest physics-step force {landing_peak:.2f} N",
    )
    ok, detail = settled("hold", cfg.target_n, 1.5)
    spread = statistics.pstdev(row["force_n"] for row in tail(segment("hold"), 1.5))
    add("holds the target force", ok and spread <= 0.2, f"{detail}, spread {spread:.3f} N")

    steer_names = [part.name for part in SELFTEST if part.steer_x or part.steer_y]
    steering = segment(*steer_names)
    in_band = sum(row["in_band"] for row in steering) / len(steering)
    add(
        "stays in the band while steered",
        in_band >= STEER_IN_BAND_SHARE,
        f"{100 * in_band:.0f}% of {len(steering) * 0.02:.0f} s inside {cfg.band_low_n:g}-{cfg.band_high_n:g} N, "
        f"range {min(row['force_n'] for row in steering):.2f}-{max(row['force_n'] for row in steering):.2f} N",
    )
    moved = _travel(rows, SELFTEST)
    add(
        "probe follows the steering keys",
        all(travelled >= STEER_DISTANCE_SHARE * commanded for _name, travelled, commanded, _slip in moved),
        ", ".join(
            f"{name} {1000 * travelled:.0f}/{1000 * commanded:.0f} mm" for name, travelled, commanded, _slip in moved
        ),
    )

    for name, target in (("dial_up", 6.0), ("dial_down", 2.0), ("dial_max", cfg.target_max_n), ("dial_back", 4.0)):
        ok, detail = settled(name, target)
        add(f"dial: {name} reaches {target:g} N", ok, detail)
    before_manual = [row for row in rows if row["time_s"] < segment("auto_off")[0]["time_s"]]
    add(
        "no trip in normal use",
        all(row["tripped"] == 0 and row["mode"] != "RETRACT" for row in before_manual)
        and max(row["force_n"] for row in before_manual) < cfg.hard_cap_n,
        f"largest step force before the manual press {max(row['force_n'] for row in before_manual):.2f} N",
    )

    auto_off = segment("auto_off")
    drift = max(row["probe_z_m"] for row in auto_off) - min(row["probe_z_m"] for row in auto_off)
    add(
        "auto-pressure off holds the height",
        all(row["mode"] == "MANUAL" for row in auto_off[1:]) and drift <= 0.002,
        f"height moved {1000 * drift:.1f} mm",
    )
    lift = segment("manual_lift")
    rise = lift[-1]["probe_z_m"] - lift[0]["probe_z_m"]
    add("manual raise lifts the probe off", rise >= 0.015 and lift[-1]["force_n"] < 0.05, f"rose {1000 * rise:.0f} mm")

    press = segment("manual_press", "locked")
    trip_index = next((i for i, row in enumerate(press) if row["mode"] == "RETRACT"), None)
    if trip_index is None:
        add(
            "hard cap trips and the probe retracts",
            False,
            f"no retract; largest force {max(r['force_n'] for r in press):.2f} N",
        )
        return checks
    trip = press[trip_index]
    after = press[trip_index:]
    released = next((row for row in after if row["force_n"] < cfg.contact_on_n), None)
    release_s = released["time_s"] - trip["time_s"] if released else float("inf")
    top = max(row["probe_z_m"] for row in after)
    add(
        "hard cap trips and the probe retracts",
        trip["force_n"] >= cfg.hard_cap_n and release_s <= 0.5 and top - trip["probe_z_m"] >= RETRACTED_M,
        f"tripped at {trip['force_n']:.2f} N, contact gone {release_s:.2f} s later, "
        f"lifted {1000 * (top - trip['probe_z_m']):.0f} mm",
    )
    overshoot = max(row["force_n"] for row in after)
    add(
        "force does not climb after the trip",
        overshoot <= trip["force_n"] + 0.5,
        f"largest step force from the trip on {overshoot:.2f} N",
    )
    locked = segment("locked")
    add(
        "lowering stays locked after the trip",
        all(row["tripped"] == 1 for row in locked)
        and min(row["probe_z_m"] for row in locked) >= trip["probe_z_m"] + RETRACTED_M - 0.005
        and max(row["force_n"] for row in locked) < 0.05,
        f"lowest {1000 * (min(row['probe_z_m'] for row in locked) - trip['probe_z_m']):.0f} mm above the trip height "
        "with the lower key held",
    )

    reengage = segment("reengage")
    ok, detail = settled("final_hold", cfg.target_n, 1.5)
    add(
        "re-engaging resumes the hold",
        ok and reengage[-1]["mode"] == "HOLD" and all(row["tripped"] == 0 for row in reengage[1:]),
        detail,
    )
    return checks


def grade_stress(rows: list[Row], cfg: PressureConfig | None = None) -> list[Check]:
    """Every check of the stress script against ``rows``."""
    cfg = cfg or PressureConfig()
    checks = [_complete(rows, STRESS)]
    if not checks[-1].passed:
        return checks

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(Check(name, bool(passed), detail))

    largest = max(row["force_n"] for row in rows)
    add(
        "no hard-cap trip",
        all(row["tripped"] == 0 and row["mode"] != "RETRACT" for row in rows) and largest < cfg.hard_cap_n,
        f"largest step force {largest:.2f} N, "
        f"largest physics-step force {max(row['force_peak_n'] for row in rows):.2f} N",
    )
    for prefix, dial_name, target in (("at8_", "dial_8", 8.0), ("at10_", "dial_10", 10.0)):
        dialled = _tail([row for row in rows if row["segment"] == dial_name], 1.0)
        mean = statistics.fmean(row["force_n"] for row in dialled)
        add(
            f"dial reaches {target:g} N",
            abs(mean - target) <= HOLD_TOLERANCE_N and abs(dialled[-1]["target_force_n"] - target) < 1e-6,
            f"dial {dialled[-1]['target_force_n']:.1f} N, force {mean:.2f} N over the last 1 s",
        )
        steering = [row for row in rows if row["segment"].startswith(prefix)]
        near = sum(abs(row["force_n"] - target) <= STRESS_TOLERANCE_N for row in steering) / len(steering)
        add(
            f"holds {target:g} N while steered",
            near >= STRESS_SHARE and all(row["mode"] == "HOLD" for row in steering),
            f"{100 * near:.0f}% of {len(steering) * 0.02:.0f} s within {STRESS_TOLERANCE_N:g} N of the dial, "
            f"range {min(row['force_n'] for row in steering):.2f}-{max(row['force_n'] for row in steering):.2f} N",
        )
    moved = _travel(rows, STRESS)
    add(
        "probe follows the steering keys",
        all(travelled >= STEER_DISTANCE_SHARE * commanded for _name, travelled, commanded, _slip in moved),
        ", ".join(
            f"{name} {1000 * travelled:.0f}/{1000 * commanded:.0f}" for name, travelled, commanded, _slip in moved
        )
        + " mm",
    )
    worst = max(moved, key=lambda item: item[3])
    add(
        "probe does not slide off course",
        worst[3] <= STRESS_SIDE_SLIP_M,
        f"largest movement across the steered direction {1000 * worst[3]:.1f} mm ({worst[0]})",
    )
    heights = [row["probe_z_m"] for row in rows if row["mode"] == "HOLD"]
    add(
        "probe stays on top of the phantom",
        max(heights) - min(heights) <= 0.035,
        f"height while holding spans {1000 * (max(heights) - min(heights)):.0f} mm",
    )
    return checks


#: The grader of each scripted mode that has one.
GRADERS = {"selftest": grade, "stress": grade_stress}


def grade_log(rows: list[Row]) -> list[Check]:
    """Grade ``rows`` with the grader of the script that wrote them."""
    stress = any(str(row["segment"]).startswith("at8_") for row in rows)
    return GRADERS["stress" if stress else "selftest"](rows)


def report(checks: list[Check]) -> str:
    width = max(len(check.name) for check in checks)
    lines = [f"  {'PASS' if check.passed else 'FAIL'}  {check.name:<{width}}  {check.detail}" for check in checks]
    failed = sum(not check.passed for check in checks)
    lines.append(f"  {len(checks) - failed}/{len(checks)} checks passed")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    checks = grade_log(load_rows(argv[0]))
    print(report(checks))
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
