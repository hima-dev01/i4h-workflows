"""How far a force on the probe tip pushes the stock arm aside.

The arm is position controlled joint by joint: each control step the inverse kinematics turns
the commanded tip offset into joint targets, and every joint pulls toward its target like a
spring. Seen from the probe tip that is a spring as well, but not one aligned with the probe:
a force ``F`` on the tip moves it by ``J K^-1 J^T F``, with ``J`` the tip's Jacobian and ``K``
the joint stiffnesses. On the stock scene pressing straight down with 8 N moves the tip about
6 mm sideways, and the slope of the phantom adds a sideways force of its own.

:class:`ArmCompliance` returns that displacement for a measured contact force, so that the arm
can be aimed the same distance the other way and the probe stays where it is steered.
"""

from __future__ import annotations

from typing import Any

Vector = tuple[float, float, float]


class ArmCompliance:
    """The probe tip's give under a force, from the arm's Jacobian and joint stiffnesses."""

    def __init__(self, env: Any, action_name: str = "arm_action", env_index: int = 0) -> None:
        from i4h_arena.tensor_utils import to_torch  # noqa: PLC0415 - needs torch

        env = getattr(env, "unwrapped", env)
        self._term = env.action_manager.get_term(action_name)
        self._robot = env.scene[self._term.cfg.asset_name]
        self._env_index = env_index
        # The action term's Jacobian has one column per joint it drives, in this order.
        joint_ids, _ = self._robot.find_joints(self._term.cfg.joint_names)
        stiffness = to_torch(self._robot.data.joint_stiffness)[env_index, joint_ids]
        if bool((stiffness <= 0.0).any()):
            raise RuntimeError("the arm's joints are not position controlled: no joint stiffness to work with")
        self._joint_compliance = 1.0 / stiffness

    def matrix(self) -> list[list[float]]:
        """Tip displacement per unit force, 3 x 3, in the robot base frame [m/N]."""
        jacobian = self._term.jacobian_b[self._env_index, :3, :]
        return ((jacobian * self._joint_compliance) @ jacobian.T).tolist()

    def give(self, force_w: Vector) -> Vector:
        """Where a force on the tip pushes it, in the robot base frame [m].

        Args:
            force_w: Force acting on the probe tip, in the world frame [N].
        """
        import torch  # noqa: PLC0415
        from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415

        from i4h_arena.tensor_utils import to_torch  # noqa: PLC0415

        jacobian = self._term.jacobian_b[self._env_index, :3, :]
        root_quat_w = to_torch(self._robot.data.root_quat_w)[self._env_index]
        force_b = quat_apply_inverse(root_quat_w, torch.tensor(force_w, dtype=jacobian.dtype, device=jacobian.device))
        give = (jacobian * self._joint_compliance) @ (jacobian.T @ force_b)
        return (float(give[0]), float(give[1]), float(give[2]))
