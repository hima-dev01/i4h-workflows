"""Contact-pressure controller for the probe's vertical axis. No simulator imports.

The arm is position controlled: its joint drives pull the probe toward a target pose, so a
target that sits below a surface the probe rests on makes the probe press, harder the lower
the target. This controller owns that target height.

With auto-pressure on it lowers the probe until it touches (``SEEK``) and then regulates the
measured contact force to the operator's target (``HOLD``). While holding, the target is kept
at a *depth below the measured probe height*, and that depth is what the force error adjusts.
The probe therefore rides over a rising or falling surface without waiting for the force to
drift first, which is what lets the operator steer sideways across a curved phantom.

Above the hard cap the probe retracts, whatever the mode, and stays up until the operator
re-engages.

Units are SI: metres, seconds, newtons. Heights are along the axis the caller chooses (the
robot base frame's z in the teleoperation policy), positive up.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    """What the controller is doing with the probe height."""

    MANUAL = "MANUAL"
    """Auto-pressure is off; the operator raises and lowers the probe by hand."""

    SEEK = "SEEK"
    """Auto-pressure is on and the probe is descending to find the surface."""

    HOLD = "HOLD"
    """Auto-pressure is on and the probe is in contact; the force is being regulated."""

    RETRACT = "RETRACT"
    """The hard force cap tripped; the probe is lifting off and ignores the operator."""


@dataclass
class PressureConfig:
    """Tunable numbers. The defaults were measured on the stock PandaPhantom scene (see NOTES.md)."""

    target_n: float = 4.0
    """Target force when a session starts [N]."""

    target_min_n: float = 0.5
    target_max_n: float = 10.0
    """Range of the pressure dial [N]. The top is kept well below ``hard_cap_n`` so that a
    dial setting can never sit on the cap."""

    dial_step_n: float = 0.5
    """One press of a dial key [N]."""

    band_low_n: float = 2.0
    band_high_n: float = 6.0
    """The comfortable scanning band shown green in the viewer [N]. Display only."""

    hard_cap_n: float = 15.0
    """At or above this the probe retracts, in every mode [N]."""

    contact_on_n: float = 0.3
    """Force at which the probe counts as touching [N]."""

    contact_off_n: float = 0.1
    contact_off_steps: int = 6
    """Contact counts as lost after this many consecutive steps below ``contact_off_n``."""

    admittance_m_per_ns: float = 0.006
    """How fast the pressing depth changes per newton of force error while holding [m/(N s)].
    With a stiffness of K N/m between target depth and force, the force error decays at
    ``admittance * K`` per second: about 5 per second on the stock scene, where K is about
    800 N/m. Twice this value overshoots a dial step by about 0.3 N; two thirds of it lets the
    force swing 3 N when the steering direction reverses on a slope."""

    hold_depth_max_m: float = 0.025
    """While holding, the target sits at most this far below the measured height [m]. On the
    stock scene the top of the dial (10 N) needs about 10 mm."""

    hold_lift_max_m: float = 0.010
    """While holding, the target sits at most this far above the measured height [m]."""

    seek_speed_mps: float = 0.005
    """Descent speed close to the surface [m/s]. The phantom is rigid, so touchdown speed sets
    the impact force: 15 mm/s lands at about 8 N on the stock scene."""

    seek_fast_speed_mps: float = 0.025
    """Descent speed while the probe is above ``seek_slow_below_m`` [m/s]."""

    seek_slow_below_m: float | None = None
    """Height below which the descent is slow, or ``None`` to descend slowly everywhere [m]."""

    seek_lead_max_m: float = 0.003
    """While seeking, and for the first moments after contact is lost, the target runs at most
    this far below the measured height [m]. It bounds how fast the probe can come down."""

    floor_m: float | None = None
    """Lowest height the target may be given, in every mode, or ``None`` for no floor [m]."""

    manual_speed_mps: float = 0.015
    """Vertical speed of the manual raise and lower keys [m/s]. Landing on the rigid phantom at
    this speed already reads about 8 N."""

    manual_lead_max_m: float = 0.025
    """In manual, the target sits at most this far above or below the measured height [m]. It is
    also how deep the operator can press by hand: well over 20 N on the stock scene, so leaning
    on the lower key does reach the hard cap, and the cap is what stops it."""

    retract_height_m: float = 0.04
    """How far the probe lifts after the hard cap trips [m]."""

    retract_speed_mps: float = 0.08
    retract_lead_max_m: float = 0.02
    retract_timeout_s: float = 3.0


@dataclass
class PressureStatus:
    """One step's outcome, for the display and the log."""

    mode: Mode
    z_target_m: float
    target_n: float
    in_contact: bool
    in_band: bool
    tripped: bool
    """True from a hard-cap trip until the operator re-engages auto-pressure."""
    trip_force_n: float
    """The force that tripped the cap, or 0.0 if it has not tripped."""
    at_floor: bool
    """True while the target height sits on the floor: the probe will not be lowered further."""


class PressureController:
    """Owns the probe's target height. Call :meth:`step` once per control step."""

    def __init__(self, cfg: PressureConfig | None = None, *, auto: bool = False) -> None:
        self.cfg = cfg or PressureConfig()
        self._validate()
        self.target_n = self._clamp_target(self.cfg.target_n)
        self._auto_requested = auto
        self.mode = Mode.MANUAL
        self.z_target = 0.0
        self.tripped = False
        self.trip_force_n = 0.0
        self.trip_count = 0
        self._depth = 0.0
        self._in_contact = False
        self._below_off_steps = 0
        self._retract_goal = 0.0
        self._retract_elapsed = 0.0
        self._at_floor = False
        self._started = False

    # -- operator commands -------------------------------------------------

    def engage(self) -> None:
        """Turn auto-pressure on. Also acknowledges a hard-cap trip. Ignored while retracting."""
        if self.mode is Mode.RETRACT:
            return
        self.tripped = False
        self.trip_force_n = 0.0
        self._auto_requested = True
        if self.mode is Mode.MANUAL:
            # The first step in SEEK moves on to HOLD if the probe is already touching.
            self.mode = Mode.SEEK

    def disengage(self) -> None:
        """Turn auto-pressure off; the probe holds its present height. Ignored while retracting."""
        if self.mode is Mode.RETRACT:
            return
        self._auto_requested = False
        self.mode = Mode.MANUAL

    def toggle(self) -> None:
        if self.auto:
            self.disengage()
        else:
            self.engage()

    @property
    def auto(self) -> bool:
        """Whether auto-pressure is on (seeking or holding)."""
        return self.mode in (Mode.SEEK, Mode.HOLD)

    def dial(self, clicks: int) -> float:
        """Turn the pressure dial by ``clicks`` steps (negative lowers). Returns the new target [N]."""
        self.target_n = self._clamp_target(self.target_n + clicks * self.cfg.dial_step_n)
        return self.target_n

    # -- stepping ----------------------------------------------------------

    def reset(self, z_measured: float) -> None:
        """Start a session or episode with the target at the probe's present height."""
        self.z_target = float(z_measured)
        self.tripped = False
        self.trip_force_n = 0.0
        self._depth = 0.0
        self._in_contact = False
        self._below_off_steps = 0
        self._at_floor = False
        self.mode = Mode.SEEK if self._auto_requested else Mode.MANUAL
        self._started = True

    def step(
        self,
        *,
        force_n: float,
        z_measured: float,
        dt: float,
        cap_force_n: float | None = None,
        manual_direction: float = 0.0,
    ) -> PressureStatus:
        """Advance one control step and return the target height to command.

        Args:
            force_n: Measured normal contact force used for regulation [N].
            z_measured: Measured probe height [m].
            dt: Control period [s].
            cap_force_n: Force checked against the hard cap [N]; ``force_n`` if not given. Pass the
                unsmoothed measurement here so that the cap reacts without filter lag.
            manual_direction: Operator's raise (+1) or lower (-1) command, used in manual only.
        """
        cfg = self.cfg
        if not self._started:
            self.reset(z_measured)
        force_n = max(0.0, float(force_n))
        cap_force = force_n if cap_force_n is None else max(0.0, float(cap_force_n))
        z_measured = float(z_measured)
        self._update_contact(force_n)

        if self.mode is not Mode.RETRACT and cap_force >= cfg.hard_cap_n:
            self._trip(cap_force, z_measured)

        self._at_floor = False
        if self.mode is Mode.RETRACT:
            self._step_retract(z_measured, dt)
        elif self.mode is Mode.MANUAL:
            self._step_manual(z_measured, dt, manual_direction)
        else:
            if self.mode is Mode.SEEK and self._in_contact:
                # Touchdown: carry the depth the descent had reached over into the force loop.
                self._depth = min(max(z_measured - self.z_target, 0.0), cfg.hold_depth_max_m)
                self.mode = Mode.HOLD
            elif self.mode is Mode.HOLD and not self._in_contact:
                self.z_target = z_measured - min(max(self._depth, 0.0), cfg.seek_lead_max_m)
                self.mode = Mode.SEEK
            if self.mode is Mode.HOLD:
                self._step_hold(force_n, z_measured, dt)
            else:
                self._step_seek(z_measured, dt)

        return PressureStatus(
            mode=self.mode,
            z_target_m=self.z_target,
            target_n=self.target_n,
            in_contact=self._in_contact,
            in_band=cfg.band_low_n <= force_n <= cfg.band_high_n,
            tripped=self.tripped,
            trip_force_n=self.trip_force_n,
            at_floor=self._at_floor,
        )

    # -- internals ---------------------------------------------------------

    def _step_hold(self, force_n: float, z_measured: float, dt: float) -> None:
        cfg = self.cfg
        # Too little force presses deeper; too much backs off, past zero depth if need be.
        self._depth += cfg.admittance_m_per_ns * (self.target_n - force_n) * dt
        self._depth = min(max(self._depth, -cfg.hold_lift_max_m), cfg.hold_depth_max_m)
        if self._below_off_steps >= 2:
            # The surface has dropped away. Follow it down no faster than a seek would,
            # so the probe does not land hard on whatever is below.
            self._depth = min(self._depth, cfg.seek_lead_max_m)
        self.z_target = z_measured - self._depth
        floor = cfg.floor_m
        if floor is not None and self.z_target <= floor:
            # Never below the floor, whatever the force asks for. A probe that has ended up
            # below it is brought back up, no faster than the hold may lift.
            self.z_target = min(floor, z_measured + cfg.hold_lift_max_m)
            self._depth = z_measured - self.z_target
            self._at_floor = True

    def _step_seek(self, z_measured: float, dt: float) -> None:
        cfg = self.cfg
        # A target left above the probe (after a lift) would have to be descended through first.
        self.z_target = min(self.z_target, z_measured)
        fast = cfg.seek_slow_below_m is not None and z_measured > cfg.seek_slow_below_m
        self.z_target -= (cfg.seek_fast_speed_mps if fast else cfg.seek_speed_mps) * dt
        self.z_target = max(self.z_target, z_measured - cfg.seek_lead_max_m)
        self._apply_floor()

    def _step_manual(self, z_measured: float, dt: float, direction: float) -> None:
        cfg = self.cfg
        direction = min(max(float(direction), -1.0), 1.0)
        if self.tripped:
            # After a hard-cap trip the probe may be raised but not lowered until the
            # operator acknowledges the trip by re-engaging.
            direction = max(direction, 0.0)
        self.z_target += direction * cfg.manual_speed_mps * dt
        self.z_target = min(max(self.z_target, z_measured - cfg.manual_lead_max_m), z_measured + cfg.manual_lead_max_m)
        if direction < 0.0:
            self._apply_floor()

    def _step_retract(self, z_measured: float, dt: float) -> None:
        cfg = self.cfg
        self._retract_elapsed += dt
        self.z_target = min(self.z_target + cfg.retract_speed_mps * dt, self._retract_goal)
        self.z_target = min(self.z_target, z_measured + cfg.retract_lead_max_m)
        lifted = z_measured >= self._retract_goal - 0.002
        if lifted or self._retract_elapsed >= cfg.retract_timeout_s:
            # Latched: the probe now waits, in manual, for the operator to re-engage.
            self.mode = Mode.MANUAL
            self.z_target = min(self.z_target, z_measured + cfg.manual_lead_max_m)

    def _trip(self, force_n: float, z_measured: float) -> None:
        self.tripped = True
        self.trip_force_n = force_n
        self.trip_count += 1
        self._auto_requested = False
        self.mode = Mode.RETRACT
        self._depth = 0.0
        self._retract_elapsed = 0.0
        self._retract_goal = z_measured + self.cfg.retract_height_m
        # Stop pressing at once, then climb.
        self.z_target = max(self.z_target, z_measured)

    def _apply_floor(self) -> None:
        floor = self.cfg.floor_m
        if floor is not None and self.z_target <= floor:
            self.z_target = floor
            self._at_floor = True

    def _update_contact(self, force_n: float) -> None:
        cfg = self.cfg
        if force_n >= cfg.contact_on_n:
            self._in_contact = True
            self._below_off_steps = 0
        elif force_n < cfg.contact_off_n:
            self._below_off_steps += 1
            if self._below_off_steps >= cfg.contact_off_steps:
                self._in_contact = False
        else:
            self._below_off_steps = 0

    def _clamp_target(self, value: float) -> float:
        return min(max(float(value), self.cfg.target_min_n), self.cfg.target_max_n)

    def _validate(self) -> None:
        cfg = self.cfg
        if not 0.0 < cfg.target_min_n <= cfg.target_max_n < cfg.hard_cap_n:
            raise ValueError(
                "need 0 < target_min_n <= target_max_n < hard_cap_n, got "
                f"{cfg.target_min_n}, {cfg.target_max_n}, {cfg.hard_cap_n}"
            )
        if cfg.dial_step_n <= 0.0:
            raise ValueError(f"dial_step_n must be positive, got {cfg.dial_step_n}")
        if not 0.0 <= cfg.contact_off_n <= cfg.contact_on_n:
            raise ValueError("need 0 <= contact_off_n <= contact_on_n")
        if cfg.admittance_m_per_ns <= 0.0:
            raise ValueError("admittance_m_per_ns must be positive")
