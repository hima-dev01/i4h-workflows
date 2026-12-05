"""Contact force between the ultrasound probe and the abdominal phantom.

The probe geometry belongs to the robot's ``panda_hand`` rigid body, so the sensor sits on
that body and is filtered to the phantom: it reports the force the phantom alone puts on the
probe, split by PhysX into its normal part (pressing) and its friction part (dragging).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Scene name of the sensor: ``env.scene[PROBE_CONTACT]``.
PROBE_CONTACT = "probe_contact"
#: The robot rigid body that carries every probe collider.
PROBE_BODY = "panda_hand"
#: Scene name of the phantom the forces are filtered to.
PHANTOM = "organs"


def probe_contact_sensor_cfg(history_length: int = 4) -> Any:
    """A contact sensor on the probe body reporting only contact with the phantom.

    Args:
        history_length: Physics steps kept. Set it to the env's decimation so that one control
            step's worth of physics steps is available to average.
    """
    from isaaclab.sensors import ContactSensorCfg  # noqa: PLC0415 - needs a running Kit

    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{PROBE_BODY}",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{PHANTOM}"],
        history_length=history_length,
        update_period=0.0,
        track_friction_forces=True,
    )


@dataclass(frozen=True)
class ForceSample:
    """Probe-on-phantom contact force over one control step. Newtons, world frame."""

    normal_n: float
    """Magnitude of the normal contact force, averaged over the step's physics steps."""

    peak_n: float
    """Largest normal force magnitude of any single physics step in the control step."""

    friction_n: float
    """Magnitude of the friction (tangential) contact force, averaged the same way."""

    normal_w: tuple[float, float, float]
    """The averaged normal force vector acting on the probe."""


ZERO_FORCE = ForceSample(normal_n=0.0, peak_n=0.0, friction_n=0.0, normal_w=(0.0, 0.0, 0.0))


class ProbeForceReader:
    """Reads :class:`ForceSample` for one environment from the scene's probe contact sensor."""

    def __init__(self, env: Any, env_index: int = 0, sensor_name: str = PROBE_CONTACT) -> None:
        env = getattr(env, "unwrapped", env)
        # The scene is not a dict: only keys() lists what it holds.
        if sensor_name not in env.scene.keys():  # noqa: SIM118
            raise KeyError(
                f"the scene has no '{sensor_name}' sensor; run on praxa.environments:PandaPhantomForce "
                "(see praxa/NOTES.md)"
            )
        self._sensor = env.scene[sensor_name]
        self._env_index = env_index

    def read(self) -> ForceSample:
        """The force over the physics steps since the previous control step."""
        from i4h_arena.tensor_utils import to_torch  # noqa: PLC0415 - needs torch

        data = self._sensor.data
        index = self._env_index
        # (history, 3): one row per physics step, most recent first; one sensor body, one filter body.
        normal = to_torch(data.normal_force_matrix_w_history)[index, :, 0, 0, :]
        normal_per_step = normal.norm(dim=-1)
        friction = data.friction_force_matrix_w_history
        friction_n = 0.0
        if friction is not None:
            friction_n = float(to_torch(friction)[index, :, 0, 0, :].norm(dim=-1).mean())
        mean_vector = normal.mean(dim=0)
        return ForceSample(
            normal_n=float(normal_per_step.mean()),
            peak_n=float(normal_per_step.max()),
            friction_n=friction_n,
            normal_w=(float(mean_vector[0]), float(mean_vector[1]), float(mean_vector[2])),
        )
