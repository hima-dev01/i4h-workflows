"""Force-aware teleoperation logic: where the probe tip should go next. No simulator imports.

An episode has two phases. ``APPROACH`` carries the probe from the robot's start pose to a
hover point above the middle of the phantom. From then on the operator steers sideways and
:class:`praxa.pressure_controller.PressureController` owns the height.

Positions are in the robot base frame, in metres; z is up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from praxa.operator_input import OperatorCommand, scale_steer
from praxa.phantom import PhantomBox
from praxa.pressure_controller import Mode, PressureConfig, PressureController, PressureStatus

Vector = tuple[float, float, float]

APPROACH = "APPROACH"


@dataclass
class TeleopConfig:
    """Tunable numbers of the teleoperation session."""

    steer_speed_mps: float = 0.03
    """Sideways speed while a steering key is held [m/s]."""

    steer_leash_m: float = 0.012
    """While a steering key is held, the sideways target runs at most this far ahead of the
    probe along the steered direction [m]. A probe that is held back is then not pulled harder
    and harder, and does not jump when it comes free. Across the steered direction, and with
    no key held, the target stays where the operator left it: a probe that the contact pushes
    aside is pulled back, not followed."""

    steer_stop_lead_m: float = 0.002
    """When a steering key is released or reversed, the target is brought back to this far
    ahead of the probe along that key's axis [m]. The arm trails its target by about 7 mm at
    full steering speed; without this the probe would coast on by that much after the key is
    let go."""

    give_smoothing_s: float = 0.04
    """Smoothing time of the sideways give that the arm is aimed against [s]. The arm is stiff
    in its joints, not along the probe's axes: the contact force also pushes the probe sideways
    (pressing straight down with 8 N, about 6 mm on the stock scene), and so does the slope of
    the phantom. The policy works out that give from the measured force and the arm's Jacobian,
    and the arm is aimed the same distance the other way."""

    give_max_m: float = 0.03
    """Largest sideways give that is compensated [m]."""

    scan_half_widths_m: tuple[float, float] = (0.050, 0.120)
    """How far from the phantom's middle the probe may be steered, along the phantom's own x
    and y axes [m]. Inside this rectangle the top of the stock phantom is no steeper than about
    35 %. Further out along x it falls away (about 75 % at 80 mm, over 100 % at 100 mm), and a
    probe that presses straight down slides off."""

    edge_margin_m: float = 0.03
    """The probe also stays this far inside the phantom's bounding box, whatever the scan rectangle [m]."""

    approach_speed_mps: float = 0.10
    """Speed of the move from the start pose to the hover point [m/s]."""

    approach_clearance_m: float = 0.025
    """Height of the hover point above the top of the phantom [m]."""

    approach_tolerance_m: float = 0.004
    """The approach is over once the probe is this close to the hover point [m]."""

    approach_settle_timeout_s: float = 3.0
    """The approach is also over this long after its target reached the hover point [s]."""

    seek_slow_clearance_m: float = 0.006
    """Auto-pressure descends slowly from this height above the top of the phantom down [m]."""

    floor_below_top_m: float = 0.05
    """Lowest height the probe is lowered to, below the top of the phantom [m]. Inside the scan
    rectangle the stock phantom's surface is at most 30 mm below its top."""

    auto_start: bool = True
    """Whether auto-pressure is on when the operator takes over."""

    pressure: PressureConfig = field(default_factory=PressureConfig)


@dataclass(frozen=True)
class TeleopOutput:
    """One control step's outcome."""

    target_position: Vector
    """Where to aim the arm: the probe tip's target, shifted sideways against the arm's give."""
    steer_target: tuple[float, float]
    """Where the operator has steered the probe tip to, sideways."""
    mode: str
    """``APPROACH``, or the pressure controller's mode: ``SEEK``, ``HOLD``, ``MANUAL`` or ``RETRACT``."""
    target_n: float
    """The pressure dial's setting [N]."""
    in_contact: bool
    tripped: bool
    trip_force_n: float
    at_floor: bool
    operating: bool
    """False during the approach, when the operator's commands are not acted on."""
    operate_time_s: float
    """Time since the operator took over [s]."""


class TeleopCore:
    """Turns measurements and operator commands into probe tip targets. Call :meth:`step` once per control step."""

    def __init__(self, cfg: TeleopConfig | None = None) -> None:
        self.cfg = cfg or TeleopConfig()
        self.controller = PressureController(self.cfg.pressure, auto=self.cfg.auto_start)
        self._phantom: PhantomBox | None = None
        self._waypoints: list[Vector] = []
        self._ramp: Vector = (0.0, 0.0, 0.0)
        self._settle_s = 0.0
        self._operating = False
        self._operate_time_s = 0.0
        self._xy_target = (0.0, 0.0)
        self._steer_sign = (0, 0)
        self._give = (0.0, 0.0)
        self.stopped_by_contact = False
        """Whether this episode's approach was cut short by an unexpected contact."""

    @property
    def operating(self) -> bool:
        """Whether the approach is over and the operator's commands are acted on."""
        return self._operating

    @property
    def operate_time_s(self) -> float:
        """Time since the operator took over [s]."""
        return self._operate_time_s

    def start_episode(self, position: Vector, phantom: PhantomBox) -> None:
        """Begin an approach from ``position`` to the hover point above ``phantom``. The dial keeps its setting."""
        cfg = self.cfg
        self._phantom = phantom
        hover_z = phantom.top_z + cfg.approach_clearance_m
        self.cfg.pressure.seek_slow_below_m = phantom.top_z + cfg.seek_slow_clearance_m
        self.cfg.pressure.floor_m = phantom.top_z - cfg.floor_below_top_m
        self._waypoints = []
        if position[2] < hover_z - cfg.approach_tolerance_m:
            # Below the top of the phantom's clearance: rise first, then move across.
            self._waypoints.append((position[0], position[1], hover_z))
        self._waypoints.append((phantom.center[0], phantom.center[1], hover_z))
        self._ramp = position
        self._settle_s = 0.0
        self._operating = False
        self._operate_time_s = 0.0
        self.stopped_by_contact = False

    def step(
        self,
        *,
        position: Vector,
        force_n: float,
        dt: float,
        command: OperatorCommand,
        cap_force_n: float | None = None,
        side_give: tuple[float, float] = (0.0, 0.0),
    ) -> TeleopOutput:
        """Advance one control step.

        Args:
            position: Measured probe tip position.
            force_n: Measured normal contact force used for regulation [N].
            dt: Control period [s].
            command: The operator's request. During the approach only the dial is acted on.
            cap_force_n: Force checked against the hard cap [N]; ``force_n`` if not given.
            side_give: How far the measured contact force pushes the probe tip sideways, x and y [m]
                (:class:`praxa.arm_compliance.ArmCompliance`). The arm is aimed against it.
        """
        if self._phantom is None:
            raise RuntimeError("call start_episode() before step()")
        if not self._operating:
            if max(force_n, cap_force_n or 0.0) >= self.cfg.pressure.contact_on_n:
                # Something is in the way: stop here and leave the next move to the operator.
                self.stopped_by_contact = True
                self._begin_operating(position, auto=False)
            elif self._approach_done(position, dt):
                self._begin_operating(position, auto=self.cfg.auto_start)
            else:
                # Nothing but the dial is acted on yet.
                if command.dial_clicks:
                    self.controller.dial(command.dial_clicks)
                return self._output(self._ramp, APPROACH, None)
        return self._operate(position, force_n, dt, command, cap_force_n, side_give)

    # -- internals ---------------------------------------------------------

    def _approach_done(self, position: Vector, dt: float) -> bool:
        cfg = self.cfg
        budget = cfg.approach_speed_mps * dt
        while self._waypoints and budget > 0.0:
            goal = self._waypoints[0]
            distance = math.dist(self._ramp, goal)
            if distance <= budget:
                self._ramp = goal
                budget -= distance
                if len(self._waypoints) > 1:
                    self._waypoints.pop(0)
                else:
                    break
            else:
                self._ramp = tuple(self._ramp[i] + (goal[i] - self._ramp[i]) * budget / distance for i in range(3))
                budget = 0.0
        goal = self._waypoints[-1]
        if self._ramp != goal:
            return False
        self._settle_s += dt
        return math.dist(position, goal) <= cfg.approach_tolerance_m or self._settle_s >= cfg.approach_settle_timeout_s

    def _begin_operating(self, position: Vector, auto: bool) -> None:
        self._operating = True
        self._operate_time_s = 0.0
        self._xy_target = (position[0], position[1])
        self._steer_sign = (0, 0)
        self._give = (0.0, 0.0)
        self.controller.reset(position[2])
        if auto:
            self.controller.engage()
        else:
            self.controller.disengage()

    def _operate(
        self,
        position: Vector,
        force_n: float,
        dt: float,
        command: OperatorCommand,
        cap_force_n: float | None,
        side_give: tuple[float, float],
    ) -> TeleopOutput:
        cfg = self.cfg
        controller = self.controller
        if command.toggle_auto:
            controller.toggle()
        if command.dial_clicks:
            controller.dial(command.dial_clicks)
        status = controller.step(
            force_n=force_n,
            z_measured=position[2],
            dt=dt,
            cap_force_n=cap_force_n,
            manual_direction=command.height,
        )

        if status.mode is Mode.RETRACT:
            # Lift straight up: no sideways motion until the probe is clear.
            self._xy_target = (position[0], position[1])
            self._steer_sign = (0, 0)
        else:
            steer = scale_steer(command)
            self._stop_released_axes(position, (steer.steer_x, steer.steer_y))
            speed = math.hypot(steer.steer_x, steer.steer_y)
            if speed > 0.0:
                x = self._xy_target[0] + steer.steer_x * cfg.steer_speed_mps * dt
                y = self._xy_target[1] + steer.steer_y * cfg.steer_speed_mps * dt
                # The leash: only along the steered direction, so that it never moves the
                # target across it or without a key held.
                along = (steer.steer_x / speed, steer.steer_y / speed)
                lead = (x - position[0]) * along[0] + (y - position[1]) * along[1]
                if lead > cfg.steer_leash_m:
                    x -= (lead - cfg.steer_leash_m) * along[0]
                    y -= (lead - cfg.steer_leash_m) * along[1]
                self._xy_target = self._phantom.keep_inside(x, y, self._xy_target, self._scan_half_widths())

        # Aim against the give in every mode: a retracting probe then lifts straight up as well.
        blend = dt / (cfg.give_smoothing_s + dt)
        give = _limited(side_give[0], side_give[1], cfg.give_max_m)
        self._give = (
            self._give[0] + (give[0] - self._give[0]) * blend,
            self._give[1] + (give[1] - self._give[1]) * blend,
        )
        self._operate_time_s += dt
        aim = (self._xy_target[0] - self._give[0], self._xy_target[1] - self._give[1], status.z_target_m)
        return self._output(aim, status.mode.value, status)

    def _stop_released_axes(self, position: Vector, steer: tuple[float, float]) -> None:
        """Bring the target back to the probe along each axis whose key was just released or reversed."""
        stop = self.cfg.steer_stop_lead_m
        target = list(self._xy_target)
        signs = tuple((value > 0.0) - (value < 0.0) for value in steer)
        for axis in (0, 1):
            was = self._steer_sign[axis]
            if was != 0 and signs[axis] != was and (target[axis] - position[axis]) * was > stop:
                target[axis] = position[axis] + was * stop
        self._xy_target = (target[0], target[1])
        self._steer_sign = signs

    def _scan_half_widths(self) -> tuple[float, float]:
        cfg = self.cfg
        half_extents = self._phantom.half_extents
        return (
            min(cfg.scan_half_widths_m[0], max(half_extents[0] - cfg.edge_margin_m, 0.0)),
            min(cfg.scan_half_widths_m[1], max(half_extents[1] - cfg.edge_margin_m, 0.0)),
        )

    def _output(self, target: Vector, mode: str, status: PressureStatus | None) -> TeleopOutput:
        return TeleopOutput(
            target_position=target,
            steer_target=self._xy_target if self._operating else (target[0], target[1]),
            mode=mode,
            target_n=self.controller.target_n,
            in_contact=status.in_contact if status else False,
            tripped=status.tripped if status else False,
            trip_force_n=status.trip_force_n if status else 0.0,
            at_floor=status.at_floor if status else False,
            operating=self._operating,
            operate_time_s=self._operate_time_s,
        )


def _limited(x: float, y: float, largest: float) -> tuple[float, float]:
    """The vector (x, y), shortened to ``largest`` if it is longer."""
    size = math.hypot(x, y)
    if size > largest:
        return (x * largest / size, y * largest / size)
    return (x, y)
