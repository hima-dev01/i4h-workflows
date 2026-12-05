"""A one-dimensional probe-on-a-surface model for CPU tests.

It is the simulator's behaviour reduced to what the controller depends on, with the numbers
measured on the stock PandaPhantom scene: in free space the probe follows its target height
with a 0.21 s lag; on the rigid surface it stops and presses with 900 N per metre of target
depth; being pushed up or let down by a moving surface adds or removes force through the
joint damping; and landing adds an impact proportional to the landing speed.
"""

from __future__ import annotations

import math

from praxa.operator_input import OperatorCommand, ScriptedOperator
from praxa.phantom import PhantomBox
from praxa.scripts import SCRIPTS, script_steps
from praxa.teleop_core import TeleopCore

#: The stock scene: phantom pose, the probe's start position, and the height it touches at.
PHANTOM = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=math.pi, half_extents=(0.127, 0.150, 0.101))
START = (0.3273, -0.0108, 0.3005)
SURFACE = 0.186

DT = 0.02


class Plant:
    """Position-controlled probe above a rigid surface."""

    def __init__(
        self,
        z: float,
        surface: float,
        stiffness: float = 900.0,
        time_constant: float = 0.21,
        impact_ns_per_m: float = 560.0,
    ) -> None:
        self.z = z
        self.surface = surface
        self.stiffness = stiffness
        self.time_constant = time_constant
        self.damping = stiffness * time_constant
        self.impact_ns_per_m = impact_ns_per_m
        self.force = 0.0
        self.velocity = 0.0
        self.resting = z <= surface

    def step(self, z_target: float, dt: float = DT, disturbance_n: float = 0.0) -> None:
        previous = self.z
        free = previous + (z_target - previous) * (1.0 - math.exp(-dt / self.time_constant))
        if free <= self.surface:
            self.z = self.surface
            force = self.stiffness * (self.z - z_target)
            if self.resting:
                # Riding the surface: the joint damping resists being moved by it.
                force += self.damping * (self.z - previous) / dt
            else:
                force += self.impact_ns_per_m * abs(self.velocity)
            self.resting = True
            self.force = max(0.0, force)
        else:
            self.z = free
            self.resting = False
            self.force = 0.0
        self.force += disturbance_n
        self.velocity = (self.z - previous) / dt


class Probe:
    """The probe tip: the vertical test plant plus a sideways lag of the same time constant.

    ``give_m_per_n`` models the arm's joint stiffness: a contact force F also pushes the probe
    ``give_m_per_n * F`` along +y, as on the stock scene (about 0.7 mm per newton along x).
    """

    def __init__(
        self, start: tuple[float, float, float] = START, surface: float = SURFACE, give_m_per_n: float = 0.0
    ) -> None:
        self.x, self.y = start[0], start[1]
        self.plant = Plant(z=start[2], surface=surface)
        self.give_m_per_n = give_m_per_n

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.plant.z)

    @property
    def force(self) -> float:
        return self.plant.force

    @property
    def give(self) -> tuple[float, float]:
        """Where the present contact force pushes the probe sideways [m]."""
        return (0.0, self.give_m_per_n * self.plant.force)

    def step(self, target) -> None:
        gain = 1.0 - math.exp(-DT / self.plant.time_constant)
        pushed = self.give[1]
        self.x += (target[0] - self.x) * gain
        self.y += (target[1] + pushed - self.y) * gain
        self.plant.step(target[2])


def simulate_session(name: str, core: TeleopCore | None = None) -> list[dict]:
    """Run a scripted session on the model and return its log rows, as :mod:`praxa.run_log` would hold them."""
    core = core or TeleopCore()
    probe = Probe()
    operator = ScriptedOperator(SCRIPTS[name])
    core.start_episode(probe.position, PHANTOM)
    band = (core.cfg.pressure.band_low_n, core.cfg.pressure.band_high_n)
    rows = []
    for step in range(script_steps(name)):
        command = operator.command(core.operate_time_s) if core.operating else OperatorCommand()
        position, force = probe.position, probe.force
        out = core.step(position=position, force_n=force, dt=DT, command=command)
        probe.step(out.target_position)
        rows.append(
            {
                "time_s": step * DT,
                "probe_x_m": position[0],
                "probe_y_m": position[1],
                "probe_z_m": position[2],
                "force_n": force,
                "force_peak_n": force,
                "target_force_n": out.target_n,
                "mode": out.mode,
                "in_band": float(band[0] <= force <= band[1]),
                "tripped": float(out.tripped),
                "wall_time_s": step * DT,
                "segment": command.segment,
            }
        )
    return rows
