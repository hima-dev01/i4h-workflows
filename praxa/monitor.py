"""The per-control-step readout the praxa policies share: measure, print, log and display.

A policy calls :meth:`ForceMonitor.measure` at the top of ``get_action`` (the sensor then
holds the step the environment has just simulated) and :meth:`ForceMonitor.report` once it
knows what it commanded.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from praxa.force_sensor import ForceSample, ProbeForceReader
from praxa.hud_render import HudState
from praxa.probe_pose import probe_pose_b
from praxa.run_log import RunLog

#: Smoothing time of the force the controller regulates on [s]: about two control steps.
CONTROL_SMOOTHING_S = 0.04
#: Smoothing time of the displayed number [s]: slow enough to read, fast enough to follow a touchdown.
DISPLAY_SMOOTHING_S = 0.12


@dataclass(frozen=True)
class Reading:
    """What was measured for the control step that just ran."""

    time_s: float
    """Simulation time since the run started."""
    episode: int
    step: int
    position: tuple[float, float, float]
    """Probe tip position in the robot base frame [m]."""
    orientation: tuple[float, float, float, float]
    """Probe tip orientation in the robot base frame, quaternion x, y, z, w."""
    force: ForceSample
    smoothed_n: float
    display_n: float


def default_log_path() -> Path:
    """``force_log.csv`` in the run directory, or a timestamped file here when there is none."""
    run_dir = os.environ.get("I4H_RUN_DIR")
    if run_dir:
        return Path(run_dir) / "force_log.csv"
    return Path.cwd() / f"praxa_force_log_{datetime.now():%Y%m%d_%H%M%S}.csv"


class ForceMonitor:
    """Reads the probe force and pose each control step and reports them three ways."""

    def __init__(
        self,
        env: Any,
        *,
        log_csv: str = "",
        print_every: int = 1,
        hud: bool = True,
        band_n: tuple[float, float] = (2.0, 6.0),
        hard_cap_n: float = 15.0,
        hint: str = "",
        show_summary_at_exit: bool = False,
    ) -> None:
        self._env = getattr(env, "unwrapped", env)
        self._reader = ProbeForceReader(self._env)
        self._print_every = print_every
        self._band_n = band_n
        self._hard_cap_n = hard_cap_n
        self.hint = hint
        self._show_summary_at_exit = show_summary_at_exit
        self._log = RunLog(log_csv or default_log_path())
        self._hud = None
        # A viewer exists with a local window and with a livestream, not in a headless run.
        if hud and bool(getattr(self._env.sim, "has_gui", False)):
            from praxa.hud import ForceHud  # noqa: PLC0415 - needs a running Kit

            self._hud = ForceHud()
            print(f"[praxa] force display: {self._hud.placement}", flush=True)
        self._steps = 0
        self._episode = 0
        self._smoothed_n = 0.0
        self._display_n = 0.0
        self._wall_start = time.perf_counter()
        self._in_band_steps = 0
        self._contact_steps = 0
        self._max_force_n = 0.0
        print(f"[praxa] logging to {self._log.path}", flush=True)

    @property
    def has_viewer(self) -> bool:
        """Whether there is a viewer: a local window or a livestream."""
        return bool(getattr(self._env.sim, "has_gui", False))

    @property
    def log_path(self) -> Path:
        return self._log.path

    def start_episode(self) -> None:
        """Forget the smoothing state; call when the environment has been reset."""
        if self._steps > 0:
            self._episode += 1
            print(f"[praxa] episode {self._episode - 1} ended; {self.summary()}", flush=True)
        self._smoothed_n = 0.0
        self._display_n = 0.0

    def measure(self) -> Reading:
        env = self._env
        dt = float(env.step_dt)
        sample = self._reader.read()
        position, orientation = probe_pose_b(env)
        self._smoothed_n += (sample.normal_n - self._smoothed_n) * dt / (CONTROL_SMOOTHING_S + dt)
        self._display_n += (sample.normal_n - self._display_n) * dt / (DISPLAY_SMOOTHING_S + dt)
        reading = Reading(
            time_s=self._steps * dt,
            episode=self._episode,
            step=int(env.episode_length_buf[0]),
            position=tuple(float(v) for v in position[0]),
            orientation=tuple(float(v) for v in orientation[0]),
            force=sample,
            smoothed_n=self._smoothed_n,
            display_n=self._display_n,
        )
        self._steps += 1
        return reading

    def report(
        self,
        reading: Reading,
        *,
        mode: str,
        target_n: float | None = None,
        command_z_m: float | None = None,
        command_xy_m: tuple[float, float] | None = None,
        aim_xy_m: tuple[float, float] | None = None,
        in_contact: bool | None = None,
        tripped: bool = False,
        trip_force_n: float = 0.0,
        at_floor: bool = False,
        segment: str = "",
    ) -> None:
        """Print, log and display one control step.

        Args:
            reading: The measurement from :meth:`measure`.
            mode: What is driving the probe: ``APPROACH``, ``SEEK``, ``HOLD``, ``MANUAL``, ``RETRACT`` or ``SWEEP``.
            target_n: The target force, or ``None`` when no target applies.
            command_z_m: The commanded probe height, or ``None`` when the policy commands no height.
            command_xy_m: Where the operator has steered the probe to, sideways, or ``None`` likewise.
            aim_xy_m: Where the arm was aimed sideways, or ``None`` likewise.
            in_contact: Whether the probe counts as touching; judged from the force when ``None``.
            tripped: Whether the hard cap is latched.
            trip_force_n: The force that tripped it.
            at_floor: Whether the commanded height sits on the floor.
            segment: Script segment name, empty when a person drives.
        """
        force_n = reading.force.normal_n
        low, high = self._band_n
        in_band = low <= force_n <= high
        if in_contact is None:
            in_contact = force_n >= 0.3
        self._in_band_steps += int(in_band)
        self._contact_steps += int(in_contact)
        self._max_force_n = max(self._max_force_n, force_n)

        if self._print_every > 0 and (self._steps - 1) % self._print_every == 0:
            target = f"  target={target_n:4.1f} N" if target_n is not None else ""
            note = f"  [{segment}]" if segment else ""
            print(
                f"[praxa] t={reading.time_s:7.2f} s  step {reading.step:5d}  "
                f"force={force_n:6.2f} N{target}  {mode}{note}",
                flush=True,
            )

        x, y, z = reading.position
        qx, qy, qz, qw = reading.orientation
        self._log.write(
            time_s=reading.time_s,
            probe_x_m=x,
            probe_y_m=y,
            probe_z_m=z,
            probe_qx=qx,
            probe_qy=qy,
            probe_qz=qz,
            probe_qw=qw,
            force_n=force_n,
            target_force_n="" if target_n is None else target_n,
            mode=mode,
            in_band=in_band,
            force_peak_n=reading.force.peak_n,
            force_smoothed_n=reading.smoothed_n,
            friction_n=reading.force.friction_n,
            command_z_m="" if command_z_m is None else command_z_m,
            command_x_m="" if command_xy_m is None else command_xy_m[0],
            command_y_m="" if command_xy_m is None else command_xy_m[1],
            aim_x_m="" if aim_xy_m is None else aim_xy_m[0],
            aim_y_m="" if aim_xy_m is None else aim_xy_m[1],
            tripped=tripped,
            episode=reading.episode,
            step=reading.step,
            wall_time_s=time.perf_counter() - self._wall_start,
            segment=segment,
        )

        if self._hud is not None:
            self._hud.show(
                HudState(
                    force_n=reading.display_n,
                    target_n=target_n if target_n is not None else 0.0,
                    mode=mode,
                    in_contact=in_contact,
                    tripped=tripped,
                    trip_force_n=trip_force_n,
                    at_floor=at_floor,
                    band_low_n=low,
                    band_high_n=high,
                    hard_cap_n=self._hard_cap_n,
                    show_target=target_n is not None,
                    hint=self.hint,
                )
            )

    def summary(self) -> str:
        """One line on the run so far."""
        dt = float(self._env.step_dt)
        sim_s = self._steps * dt
        wall_s = time.perf_counter() - self._wall_start
        contact_s = self._contact_steps * dt
        share = 100.0 * self._in_band_steps / self._contact_steps if self._contact_steps else 0.0
        return (
            f"{self._steps} steps, {sim_s:.1f} s simulated in {wall_s:.1f} s "
            f"({sim_s / wall_s if wall_s > 0 else 0.0:.2f}x real time); in contact {contact_s:.1f} s, "
            f"{share:.0f}% of it inside {self._band_n[0]:g}-{self._band_n[1]:g} N; peak {self._max_force_n:.1f} N; "
            f"log {self._log.path}"
        )

    def close(self) -> None:
        if self._show_summary_at_exit and self._steps > 0:
            self._show_summary_at_exit = False
            print(f"[praxa] {self.summary()}", flush=True)
        self._log.close()
        if self._hud is not None:
            self._hud.close()
            self._hud = None
