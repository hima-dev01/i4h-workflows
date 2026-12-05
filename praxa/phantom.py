"""Where the abdominal phantom is, in the robot base frame.

The phantom's pose comes from the physics state (the stock task moves it at every reset);
its size comes from the asset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from praxa.force_sensor import PHANTOM

#: Half-extents of the stock phantom along its own x, y, z axes [m], measured from the asset.
STOCK_HALF_EXTENTS_M = (0.127, 0.150, 0.101)


@dataclass(frozen=True)
class PhantomBox:
    """The phantom's bounding box: centred on its root, turned about the vertical axis."""

    center: tuple[float, float, float]
    """Root position in the robot base frame [m]."""
    yaw_rad: float
    """Rotation about the base frame's z axis."""
    half_extents: tuple[float, float, float]

    @property
    def top_z(self) -> float:
        """Height of the box's top face; no part of the phantom is higher."""
        return self.center[2] + self.half_extents[2]

    def to_local(self, x: float, y: float) -> tuple[float, float]:
        """A base-frame point as an offset from the phantom's middle along the phantom's own x and y axes."""
        cos_yaw, sin_yaw = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        dx, dy = x - self.center[0], y - self.center[1]
        return cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy

    def from_local(self, local_x: float, local_y: float) -> tuple[float, float]:
        """The inverse of :meth:`to_local`."""
        cos_yaw, sin_yaw = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return (
            self.center[0] + cos_yaw * local_x - sin_yaw * local_y,
            self.center[1] + sin_yaw * local_x + cos_yaw * local_y,
        )

    def clamp_xy(self, x: float, y: float, margin_m: float) -> tuple[float, float]:
        """The point of the footprint, shrunk by ``margin_m`` on every side, nearest to ``(x, y)``."""
        local_x, local_y = self.to_local(x, y)
        limit_x = max(self.half_extents[0] - margin_m, 0.0)
        limit_y = max(self.half_extents[1] - margin_m, 0.0)
        return self.from_local(min(max(local_x, -limit_x), limit_x), min(max(local_y, -limit_y), limit_y))

    def keep_inside(
        self, x: float, y: float, start: tuple[float, float], half_widths: tuple[float, float]
    ) -> tuple[float, float]:
        """Where a move from ``start`` towards ``(x, y)`` may end.

        The point stays inside the rectangle of ``half_widths`` about the phantom's middle,
        along the phantom's own x and y axes. A start outside the rectangle is not pulled in:
        along each axis the point may then stay where it is or move inward, but no further out.
        """
        local = self.to_local(x, y)
        local_start = self.to_local(*start)
        kept = []
        for value, begin, half_width in zip(local, local_start, half_widths, strict=False):
            low, high = min(-half_width, begin), max(half_width, begin)
            kept.append(min(max(value, low), high))
        return self.from_local(kept[0], kept[1])


def phantom_half_extents(env: Any, env_index: int = 0) -> tuple[float, float, float]:
    """Half-extents of the phantom along its own axes, read from the stage; the stock values if that fails."""
    try:
        from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415 - needs a running Kit

        env = getattr(env, "unwrapped", env)
        stage = env.sim.stage
        prim = stage.GetPrimAtPath(f"{env.scene.env_prim_paths[env_index]}/{PHANTOM}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        size = cache.ComputeUntransformedBound(prim).ComputeAlignedRange().GetSize()
        scale = Gf.Transform(UsdGeom.Xformable(prim).GetLocalTransformation()).GetScale()
        half = tuple(0.5 * abs(size[i] * scale[i]) for i in range(3))
        if all(0.02 <= value <= 1.0 for value in half):
            return half
    except Exception:  # noqa: BLE001 - any stage surprise falls back to the measured asset size
        pass
    return STOCK_HALF_EXTENTS_M


def locate_phantom(env: Any, half_extents: tuple[float, float, float], env_index: int = 0) -> PhantomBox:
    """The phantom's box from its present physics pose."""
    from isaaclab.utils.math import euler_xyz_from_quat, subtract_frame_transforms  # noqa: PLC0415

    from i4h_arena.tensor_utils import to_torch  # noqa: PLC0415 - needs torch

    env = getattr(env, "unwrapped", env)
    robot, phantom = env.scene["robot"].data, env.scene[PHANTOM].data
    position, orientation = subtract_frame_transforms(
        to_torch(robot.root_pos_w),
        to_torch(robot.root_quat_w),
        to_torch(phantom.root_pos_w),
        to_torch(phantom.root_quat_w),
    )
    _roll, _pitch, yaw = euler_xyz_from_quat(orientation)
    return PhantomBox(
        center=tuple(float(v) for v in position[env_index]),
        yaw_rad=float(yaw[env_index]),
        half_extents=half_extents,
    )
