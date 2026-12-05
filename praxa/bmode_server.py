"""Renders B-mode ultrasound frames for probe poses. Runs in the ultrasound simulator's environment.

``praxa/setup_ultrasound.sh`` builds NVIDIA's ray-traced ultrasound simulator into
``praxa/.ultrasound/venv``. That environment is not the simulator's, so this is a process of
its own: :class:`praxa.bmode.BModeClient` starts it and talks to it over its pipes.

    praxa/.ultrasound/venv/bin/python -I praxa/bmode_server.py --mesh-dir praxa/.ultrasound/mesh

Requests arrive on stdin, one JSON object per line::

    {"id": 7, "p": [x, y, z], "r": [9 numbers, row major], "mirror": true}

``p`` is the middle of the transducer face in the mesh frame [mm] and ``r`` the imaging
frame's rotation there (columns: along the array, across it, along the beam). Answers leave
on stdout as a 1-byte kind, a 4-byte little-endian length and that many bytes:

- ``R``: ready, once; JSON with the image size and scale.
- ``F``: a frame; ``<IHH`` id, width, height, then width x height grey levels, top row first.
- ``N``: no frame for this pose; ``<I`` id, then the reason as text.
- ``E``: the server is giving up; the reason as text.

The simulator's own messages go to stderr, which the client sends to a log file.

The probe is put on the skin of the mesh under where it is: the phantom's collision shape
in the scene and the organ meshes differ by up to 20 mm in height, and a probe that hovers
over the mesh's skin or sits inside it would give an image no real scan shows. It rests on
a thin layer of gel: the simulator takes every ray to start outside the body, so a
transducer face inside the skin mesh leaves a black wedge under its middle.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

#: Organ meshes and the simulator material each is given, as in the simulator's own example.
ORGANS = (
    ("Tumor1", "fat"),
    ("Tumor2", "water"),
    ("Liver", "liver"),
    ("Skin", "fat"),
    ("Bone", "bone"),
    ("Vessels", "water"),
    ("Gallbladder", "water"),
    ("Spleen", "liver"),
    ("Heart", "liver"),
    ("Stomach", "water"),
    ("Pancreas", "liver"),
    ("Small_bowel", "water"),
    ("Colon", "water"),
)
SKIN = "Skin"

#: The transducer: a curved abdominal array, the simulator's default.
ELEMENTS = 256
SECTOR_DEG = 73.0
RADIUS_MM = 45.0
FREQUENCY_MHZ = 2.5
ELEVATION_MM = 7.0
DEPTH_MM = 180.0
#: Echo levels shown, relative to the strongest [dB].
DYNAMIC_RANGE_DB = 60.0
#: Size of the simulator's own image [pixels].
RAW_SIZE = (500, 500)
#: Width of the frames sent [pixels]; the height follows from the image's proportions.
FRAME_WIDTH = 380
#: Gel between the middle of the transducer face and the skin [mm]. The whole face must stay
#: outside the skin mesh, and the skin map is only good to a millimetre or so.
GEL_MM = 2.0


class SkinMap:
    """Height of the front of the body under each point: the skin's smallest y over an (x, z) grid.

    In the mesh frame y runs from the front of the body to the back, so the front skin is
    where y is smallest.
    """

    def __init__(self, vertices_mm: np.ndarray, cell_mm: float = 3.0) -> None:
        if vertices_mm.ndim != 2 or vertices_mm.shape[1] != 3 or len(vertices_mm) == 0:
            raise ValueError("the skin needs vertices as an (n, 3) array")
        self.cell_mm = float(cell_mm)
        self._x0 = float(vertices_mm[:, 0].min())
        self._z0 = float(vertices_mm[:, 2].min())
        columns = ((vertices_mm[:, 0] - self._x0) / cell_mm).astype(int)
        rows = ((vertices_mm[:, 2] - self._z0) / cell_mm).astype(int)
        self._front = np.full((rows.max() + 1, columns.max() + 1), np.inf)
        np.minimum.at(self._front, (rows, columns), vertices_mm[:, 1])
        self._front[np.isinf(self._front)] = np.nan

    def front_y(self, x_mm: float, z_mm: float) -> float:
        """The front skin's y under ``(x, z)``, or ``nan`` where there is no body."""
        column = (x_mm - self._x0) / self.cell_mm - 0.5
        row = (z_mm - self._z0) / self.cell_mm - 0.5
        column0, row0 = math.floor(column), math.floor(row)
        total = weight_sum = 0.0
        for d_row in (0, 1):
            for d_column in (0, 1):
                r, c = row0 + d_row, column0 + d_column
                if 0 <= r < self._front.shape[0] and 0 <= c < self._front.shape[1]:
                    value = self._front[r, c]
                    weight = (1.0 - abs(row - r)) * (1.0 - abs(column - c))
                    if not math.isnan(value) and weight > 0.0:
                        total += weight * value
                        weight_sum += weight
        # Fewer than half the weight means the point is at or beyond the body's outline.
        return total / weight_sum if weight_sum >= 0.5 else math.nan

    def on_skin(self, position_mm, beam, gel_mm: float = GEL_MM) -> np.ndarray | None:
        """``position_mm`` moved along the beam to just in front of the skin, or ``None`` if the beam misses the body.

        Args:
            position_mm: Where the transducer face is, in the mesh frame.
            beam: Unit vector along the beam. It must point into the body: toward +y.
            gel_mm: How far in front of the skin to put the face.
        """
        point = np.asarray(position_mm, dtype=float)
        beam = np.asarray(beam, dtype=float)
        if beam[1] < 0.3:
            return None
        for _ in range(6):
            front = self.front_y(point[0], point[2])
            if math.isnan(front):
                return None
            point = point + beam * ((front - point[1]) / beam[1])
        return point - beam * gel_mm


def read_obj_vertices(path: Path) -> np.ndarray:
    """The vertices of a Wavefront OBJ file as an (n, 3) array."""
    values: list[bytes] = []
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b"v "):
                values.extend(line.split()[1:4])
    return np.array(values, dtype=float).reshape(-1, 3)


def euler_from_rotation(rotation: np.ndarray) -> np.ndarray:
    """``(rx, ry, rz)`` with ``rotation = Rz(rz) Ry(ry) Rx(rx)``, the simulator's pose convention [rad]."""
    ry = -math.asin(max(-1.0, min(1.0, float(rotation[2, 0]))))
    rx = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    rz = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return np.array([rx, ry, rz], dtype=np.float32)


def to_grey(echo_db: np.ndarray, dynamic_range_db: float = DYNAMIC_RANGE_DB) -> np.ndarray:
    """Echo levels in dB (0 is the strongest) as grey levels 0 to 255; pixels outside the sector come out black."""
    level = np.clip((np.nan_to_num(echo_db, nan=-1e9) + dynamic_range_db) / dynamic_range_db, 0.0, 1.0)
    return (level * 255.0 + 0.5).astype(np.uint8)


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """``image`` resampled to ``height`` x ``width`` by linear interpolation."""

    def taps(count_in: int, count_out: int):
        position = (np.arange(count_out) + 0.5) * count_in / count_out - 0.5
        low = np.clip(np.floor(position).astype(int), 0, count_in - 1)
        high = np.clip(low + 1, 0, count_in - 1)
        return low, high, np.clip(position - low, 0.0, 1.0)

    row_low, row_high, row_weight = taps(image.shape[0], height)
    column_low, column_high, column_weight = taps(image.shape[1], width)
    source = image.astype(np.float32)
    rows = source[row_low] * (1.0 - row_weight)[:, None] + source[row_high] * row_weight[:, None]
    out = rows[:, column_low] * (1.0 - column_weight) + rows[:, column_high] * column_weight
    return (out + 0.5).astype(np.uint8)


def send(stream, kind: bytes, payload: bytes) -> None:
    stream.write(kind + struct.pack("<I", len(payload)) + payload)
    stream.flush()


def serve(mesh_dir: Path, requests, answers) -> None:
    import ultrasound_simulator.cuda as rs  # noqa: PLC0415 - only in the simulator's environment

    materials = rs.Materials()
    world = rs.World("water")
    for name, material in ORGANS:
        world.add(rs.Mesh(str(mesh_dir / f"{name}.obj"), materials.get_index(material)))
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    params = rs.SimParams()
    params.conv_psf = True
    params.buffer_size = 4096
    params.t_far = DEPTH_MM
    params.b_mode_size = RAW_SIZE
    skin = SkinMap(read_obj_vertices(mesh_dir / f"{SKIN}.obj"))

    def render(position_mm: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        pose = rs.Pose(position=position_mm.astype(np.float32), rotation=euler_from_rotation(rotation))
        probe = rs.CurvilinearProbe(
            pose,
            num_elements_x=ELEMENTS,
            sector_angle=SECTOR_DEG,
            radius=RADIUS_MM,
            frequency=FREQUENCY_MHZ,
            elevational_height=ELEVATION_MM,
            num_el_samples=1,
        )
        return np.asarray(simulator.simulate(probe, params))

    # One frame to learn the image's scale, which the simulator reports after it has rendered.
    start = skin.on_skin((0.0, -500.0, 0.0), (0.0, 1.0, 0.0))
    if start is None:
        raise RuntimeError("the skin mesh has no surface under its own origin")
    render(start, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]))  # beam along +y
    x_min, x_max = float(simulator.get_min_x()), float(simulator.get_max_x())
    z_min, z_max = float(simulator.get_min_z()), float(simulator.get_max_z())
    width_mm, height_mm = x_max - x_min, z_max - z_min
    width = FRAME_WIDTH
    height = int(round(width * height_mm / width_mm))
    ready = {
        "width": width,
        "height": height,
        "mm_per_pixel": width_mm / width,
        # The transducer face is this far below the top edge; depth is measured from it.
        "face_row": height * z_max / height_mm,
        "depth_mm": DEPTH_MM,
        "frequency_mhz": FREQUENCY_MHZ,
    }
    send(answers, b"R", json.dumps(ready).encode())

    for line in requests:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        if request.get("quit"):
            break
        frame_id = int(request["id"])
        rotation = np.array(request["r"], dtype=float).reshape(3, 3)
        position = skin.on_skin(request["p"], rotation[:, 2])
        if position is None:
            send(answers, b"N", struct.pack("<I", frame_id) + b"the probe is not over the body")
            continue
        grey = resize(to_grey(render(position, rotation)), width, height)
        if request.get("mirror"):
            grey = grey[:, ::-1]
        send(answers, b"F", struct.pack("<IHH", frame_id, width, height) + np.ascontiguousarray(grey).tobytes())


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--mesh-dir", type=Path, required=True, help="directory holding the organ meshes (*.obj)")
    args = cli.parse_args()

    # Keep the real stdout for the answers; whatever else writes to stdout (the simulator's
    # log lines) goes to stderr instead.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        missing = [name for name, _ in ORGANS if not (args.mesh_dir / f"{name}.obj").is_file()]
        if missing:
            raise FileNotFoundError(f"missing organ meshes in {args.mesh_dir}: {', '.join(missing)}")
        serve(args.mesh_dir, sys.stdin, answers)
    except Exception as error:  # noqa: BLE001 - report every failure to the client, then stop
        with contextlib.suppress(OSError):
            send(answers, b"E", f"{type(error).__name__}: {error}".encode())
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
