"""Probe pose in the robot base frame, and the arm action that moves it to a target pose.

The stock PandaPhantom arm action is a relative inverse-kinematics command: each control
step it takes ``[dx, dy, dz, rx, ry, rz]`` and aims the probe's tool-centre point (TCP) at
its measured pose plus that offset (position in metres, rotation as a rotation vector, both
in the robot base frame). Commanding ``target - measured`` every step therefore holds an
absolute target pose.
"""

from __future__ import annotations

from typing import Any

import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul

from i4h_arena.envcfg._surgical import tcp_pose_in_root


def probe_pose_b(env: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """TCP position ``(num_envs, 3)`` and ``xyzw`` orientation ``(num_envs, 4)`` in the robot base frame."""
    return tcp_pose_in_root(getattr(env, "unwrapped", env), "ee_frame", "robot")


def pose_target_action(
    pos_b: torch.Tensor, quat_b: torch.Tensor, target_pos_b: torch.Tensor, target_quat_b: torch.Tensor
) -> torch.Tensor:
    """The relative-IK action ``(num_envs, 6)`` that aims the probe at a target pose.

    Args:
        pos_b: Measured TCP position in the robot base frame [m].
        quat_b: Measured TCP orientation, ``xyzw``.
        target_pos_b: Target TCP position in the same frame [m].
        target_quat_b: Target TCP orientation, ``xyzw``.
    """
    rotation = axis_angle_from_quat(quat_mul(target_quat_b, quat_conjugate(quat_b)))
    return torch.cat([target_pos_b - pos_b, rotation], dim=-1)
