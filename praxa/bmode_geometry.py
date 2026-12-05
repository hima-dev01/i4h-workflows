"""Where the probe is in the organ meshes' frame, for the B-mode image. No simulator imports.

Three frames are chained, as the stock scene defines them:

- the organ meshes (``Skin.obj``, ``Liver.obj``, ...), in millimetres, with x toward the
  patient's left, y toward the back and z toward the head;
- the phantom in the scene (``organs``), in metres, lying on its back: the scene's
  ``mesh_to_organ_transform`` is a quarter turn about x, so the phantom's x is the patient's
  left, its y the head and its z, up, the front;
- the probe's tool-centre point (TCP), whose z points out of the transducer; the scene's
  ``ee_to_us_transform`` turns it a quarter turn about z into the imaging frame: x along the
  transducer array (the image's width), y across it, z along the beam.

Matrices are 3 x 3 nested lists or arrays, row major; quaternions are ``(x, y, z, w)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Rotation taking phantom-frame coordinates to mesh-frame coordinates: mesh (x, y, z) = phantom (x, -z, y).
MESH_FROM_PHANTOM = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
#: Orientation of the imaging frame in the TCP frame: a quarter turn about z, clockwise seen from behind the probe.
TCP_FROM_IMAGING = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rotation_from_quat(quat_xyzw) -> np.ndarray:
    """Rotation matrix of an ``(x, y, z, w)`` quaternion."""
    x, y, z, w = (float(value) for value in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def yaw_rotation(yaw_rad: float) -> np.ndarray:
    """Rotation by ``yaw_rad`` about the vertical axis."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class ImagingPose:
    """The probe's imaging frame in the mesh frame."""

    position_mm: tuple[float, float, float]
    """The middle of the transducer face."""
    rotation: tuple[tuple[float, float, float], ...]
    """Columns: along the array, across it, along the beam."""

    @property
    def lateral(self) -> tuple[float, float, float]:
        """The direction along the transducer array: toward the image's right before any mirroring."""
        return tuple(row[0] for row in self.rotation)

    @property
    def beam(self) -> tuple[float, float, float]:
        return tuple(row[2] for row in self.rotation)


def imaging_pose_in_mesh(tcp_position_b, tcp_quat_b, phantom_center_b, phantom_yaw_rad: float) -> ImagingPose:
    """The imaging frame in the mesh frame, from poses in the robot base frame.

    Args:
        tcp_position_b: TCP position [m].
        tcp_quat_b: TCP orientation, ``(x, y, z, w)``.
        phantom_center_b: Position of the phantom's root [m].
        phantom_yaw_rad: The phantom's turn about the vertical axis. It lies flat on the table.
    """
    base_from_phantom = yaw_rotation(phantom_yaw_rad)
    offset = np.asarray(tcp_position_b, dtype=float) - np.asarray(phantom_center_b, dtype=float)
    position = MESH_FROM_PHANTOM @ (base_from_phantom.T @ offset) * 1000.0
    rotation = MESH_FROM_PHANTOM @ base_from_phantom.T @ rotation_from_quat(tcp_quat_b) @ TCP_FROM_IMAGING
    return ImagingPose(
        position_mm=tuple(float(value) for value in position),
        rotation=tuple(tuple(float(value) for value in row) for row in rotation),
    )


@dataclass(frozen=True)
class ImageSides:
    """How the image is laid out for the reader."""

    mirror: bool
    """Whether to mirror the image left to right, so that it follows the reading convention."""
    left: str
    right: str
    """What lies toward the image's left and right edges."""
    plane: str
    """``longitudinal`` (along the body) or ``transverse`` (across it)."""


def image_sides(lateral_in_mesh) -> ImageSides:
    """The usual reading convention for an abdominal scan.

    A longitudinal image has the patient's head on the left; a transverse one has the
    patient's right on the left, as if seen from the feet.

    Args:
        lateral_in_mesh: Direction along the transducer array in the mesh frame, which the
            unmirrored image has on its right.
    """
    toward_left_side, _toward_back, toward_head = (float(value) for value in lateral_in_mesh)
    if abs(toward_head) >= abs(toward_left_side):
        return ImageSides(mirror=toward_head > 0.0, left="head", right="feet", plane="longitudinal")
    return ImageSides(mirror=toward_left_side < 0.0, left="patient's right", right="patient's left", plane="transverse")
