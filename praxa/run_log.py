"""Per-run CSV log of the scan: time, probe pose, measured force and target force.

One row per control step. The first columns are the ones a reviewer needs; the rest explain
what the controller was doing. Each row is written as it happens, so a run that is
interrupted keeps everything up to its last step.
"""

from __future__ import annotations

import atexit
import csv
from pathlib import Path
from typing import Any

#: Column order. ``probe_*`` is the probe tip pose in the robot base frame (metres; quaternion x, y, z, w).
FIELDS = (
    "time_s",
    "probe_x_m",
    "probe_y_m",
    "probe_z_m",
    "probe_qx",
    "probe_qy",
    "probe_qz",
    "probe_qw",
    "force_n",
    "target_force_n",
    "mode",
    "in_band",
    "force_peak_n",
    "force_smoothed_n",
    "friction_n",
    "command_z_m",
    "command_x_m",
    "command_y_m",
    "aim_x_m",
    "aim_y_m",
    "tripped",
    "episode",
    "step",
    "wall_time_s",
    "segment",
)

#: What each column holds, written to ``<log>.columns.txt`` beside the CSV.
FIELD_HELP = {
    "time_s": "simulation time since the run started [s]",
    "probe_x_m": "probe tip position in the robot base frame, x (away from the robot) [m]",
    "probe_y_m": "probe tip position, y (to the robot's left) [m]",
    "probe_z_m": "probe tip position, z (up) [m]",
    "probe_qx": "probe tip orientation in the robot base frame, quaternion x",
    "probe_qy": "quaternion y",
    "probe_qz": "quaternion z",
    "probe_qw": "quaternion w",
    "force_n": "measured normal contact force of the phantom on the probe, mean over this control step [N]",
    "target_force_n": (
        "target force set on the pressure dial [N], regulated to while mode is HOLD; empty in runs without a target"
    ),
    "mode": "APPROACH, SEEK, HOLD, MANUAL, RETRACT or SWEEP",
    "in_band": "1 if force_n is inside the green band, else 0",
    "force_peak_n": "largest normal force of any single physics step within this control step [N]",
    "force_smoothed_n": "force_n after the smoothing the controller regulates on [N]",
    "friction_n": "friction (tangential) contact force, mean over this control step [N]",
    "command_z_m": "height the controller commanded for the probe tip [m]",
    "command_x_m": "where the operator has steered the probe tip to, x [m]",
    "command_y_m": "where the operator has steered the probe tip to, y [m]",
    "aim_x_m": "where the arm was aimed, x: command_x_m shifted against the arm's give under the contact force [m]",
    "aim_y_m": "where the arm was aimed, y [m]",
    "tripped": "1 from a hard-cap trip until the operator re-engages auto-pressure, else 0",
    "episode": "episode number within the run, from 0",
    "step": "control step within the episode",
    "wall_time_s": "wall-clock time since the run started [s]",
    "segment": "script segment name during scripted runs; empty when a person drives",
}


class RunLog:
    """Writes one CSV row per control step."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Line buffered: the simulator can end the process without running exit handlers.
        self._file = self.path.open("w", newline="", buffering=1)
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self.rows = 0
        columns = self.path.with_suffix(".columns.txt")
        columns.write_text("".join(f"{name}: {FIELD_HELP[name]}\n" for name in FIELDS))
        atexit.register(self.close)

    def write(self, **row: Any) -> None:
        """Append a row. Columns not given are left empty; unknown columns are an error."""
        if self._file is None:
            return
        self._writer.writerow({name: _format(value) for name, value in row.items()})
        self.rows += 1

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def _format(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


_TEXT_FIELDS = ("mode", "segment")


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """A log's rows with the numeric columns as floats; empty cells become ``nan``."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} lacks columns {missing}")
        for raw in reader:
            row: dict[str, Any] = dict(raw)
            for name in FIELDS:
                if name not in _TEXT_FIELDS:
                    row[name] = float(raw[name]) if raw[name] != "" else float("nan")
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], contact_n: float = 0.3) -> str:
    """One line on a run: how long, how much of it in contact and in the band, the largest force, the trips."""
    if not rows:
        return "no steps logged"
    step_s = rows[1]["time_s"] - rows[0]["time_s"] if len(rows) > 1 else 0.02
    contact = [row for row in rows if row["force_n"] >= contact_n]
    in_band = sum(row["in_band"] for row in contact)
    trips = sum(
        1
        for before, row in zip(rows, rows[1:], strict=False)
        if row["mode"] == "RETRACT" and before["mode"] != "RETRACT"
    )
    wall_s = rows[-1]["wall_time_s"]
    sim_s = len(rows) * step_s
    speed = sim_s / wall_s if wall_s > 0 else 0.0
    parts = [
        f"{len(rows)} steps, {sim_s:.1f} s simulated in {wall_s:.0f} s ({speed:.2f}x real time)",
        f"in contact {len(contact) * step_s:.1f} s",
    ]
    if contact:
        parts.append(f"{100.0 * in_band / len(contact):.0f}% of that in the band")
    parts.append(f"largest force {max(row['force_n'] for row in rows):.1f} N")
    parts.append(f"hard-cap trips {trips}")
    return "; ".join(parts)
