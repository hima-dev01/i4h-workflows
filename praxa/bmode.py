"""Client of the B-mode frame server. No simulator imports.

The ultrasound simulator lives in an environment of its own (``praxa/setup_ultrasound.sh``),
so the frames come from another process, :mod:`praxa.bmode_server`. :class:`BModeClient`
starts it and keeps asking for the newest probe pose only: a control step hands over a pose
and takes whatever frame is ready, and never waits. If the server cannot start or stops,
the client says so in :attr:`BModeClient.status` and the scan goes on without the image.
"""

from __future__ import annotations

import json
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from praxa.bmode_geometry import ImagingPose

ROOT = Path(__file__).resolve().parents[1]
ULTRASOUND_DIR = ROOT / "praxa" / ".ultrasound"
SERVER_PYTHON = ULTRASOUND_DIR / "venv" / "bin" / "python"
MESH_DIR = ULTRASOUND_DIR / "mesh"
SERVER_SCRIPT = ROOT / "praxa" / "bmode_server.py"

STARTING = "starting"
READY = "ready"
STOPPED = "stopped"


@dataclass(frozen=True)
class Frame:
    """One B-mode image."""

    frame_id: int
    width: int
    height: int
    pixels: bytes
    """Grey levels, ``width * height`` of them, top row first; empty if there is no image for the pose."""
    note: str = ""
    """Why there is no image, when there is none."""


@dataclass(frozen=True)
class ImageScale:
    """Size and scale of the server's frames."""

    width: int
    height: int
    mm_per_pixel: float
    face_row: float
    """Row of the transducer face; depth is measured down from it."""
    depth_mm: float
    frequency_mhz: float


def server_command() -> list[str]:
    """The command that starts the frame server from the built simulator environment."""
    # -I: the server reads downloaded mesh files and must not pick up this process's Python paths.
    return [str(SERVER_PYTHON), "-I", str(SERVER_SCRIPT), "--mesh-dir", str(MESH_DIR)]


def available() -> str:
    """Empty if the frame server can be started here, else what is missing."""
    if not SERVER_PYTHON.is_file():
        return f"the ultrasound simulator is not built ({SERVER_PYTHON} is missing): run praxa/setup_ultrasound.sh"
    if not (MESH_DIR / "Skin.obj").is_file():
        return f"the organ meshes are missing from {MESH_DIR}: run praxa/setup_ultrasound.sh"
    return ""


class BModeClient:
    """Asks the frame server for images of the newest probe pose, in the background."""

    def __init__(self, command: list[str] | None = None, log_path: str | Path | None = None) -> None:
        self.status = STARTING
        """``starting``, ``ready``, ``stopped``, or the reason the server is not usable."""
        self.scale: ImageScale | None = None
        self.frames_received = 0
        self._lock = threading.Condition()
        self._pending: dict | None = None
        self._frame: Frame | None = None
        self._next_id = 0
        self._closing = False
        self._process: subprocess.Popen | None = None
        self._log = None
        try:
            if log_path is not None:
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                self._log = open(log_path, "ab")  # noqa: SIM115 - held for the server's lifetime
            self._process = subprocess.Popen(
                command or server_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log if self._log is not None else subprocess.DEVNULL,
            )
        except OSError as error:
            self.status = f"could not start the frame server: {error}"
            return
        self._thread = threading.Thread(target=self._run, name="praxa-bmode", daemon=True)
        self._thread.start()

    @property
    def usable(self) -> bool:
        return self.status in (STARTING, READY)

    def request(self, pose: ImagingPose, mirror: bool = False) -> int:
        """Ask for an image at ``pose``. Replaces a request that has not been sent yet. Returns its id."""
        with self._lock:
            self._next_id += 1
            self._pending = {
                "id": self._next_id,
                "p": [round(value, 3) for value in pose.position_mm],
                "r": [round(value, 6) for row in pose.rotation for value in row],
                "mirror": bool(mirror),
            }
            self._lock.notify_all()
            return self._next_id

    def latest(self) -> Frame | None:
        """The newest frame received, or ``None`` before the first."""
        with self._lock:
            return self._frame

    def wait_for(self, frame_id: int, timeout_s: float) -> Frame | None:
        """Block until the frame of request ``frame_id`` or a later one is in, for tests and checks."""
        with self._lock:
            self._lock.wait_for(
                lambda: (self._frame is not None and self._frame.frame_id >= frame_id) or not self.usable, timeout_s
            )
            frame = self._frame
            return frame if frame is not None and frame.frame_id >= frame_id else None

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._lock.notify_all()
        process = self._process
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3.0)
            self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None
        if self.usable:
            self.status = STOPPED

    # -- the background thread -------------------------------------------------

    def _run(self) -> None:
        process = self._process
        try:
            kind, payload = self._read(process)
            if kind == b"E":
                raise RuntimeError(payload.decode(errors="replace"))
            if kind != b"R":
                raise RuntimeError(f"unexpected first answer {kind!r}")
            info = json.loads(payload)
            self.scale = ImageScale(
                width=int(info["width"]),
                height=int(info["height"]),
                mm_per_pixel=float(info["mm_per_pixel"]),
                face_row=float(info["face_row"]),
                depth_mm=float(info["depth_mm"]),
                frequency_mhz=float(info["frequency_mhz"]),
            )
            with self._lock:
                self.status = READY
                self._lock.notify_all()
            while True:
                with self._lock:
                    self._lock.wait_for(lambda: self._pending is not None or self._closing)
                    if self._closing:
                        return
                    request, self._pending = self._pending, None
                process.stdin.write((json.dumps(request) + "\n").encode())
                process.stdin.flush()
                kind, payload = self._read(process)
                if kind == b"F":
                    frame_id, width, height = struct.unpack_from("<IHH", payload)
                    frame = Frame(frame_id, width, height, payload[8:])
                    if len(frame.pixels) != width * height:
                        raise RuntimeError(f"frame of {len(frame.pixels)} bytes for {width} x {height} pixels")
                elif kind == b"N":
                    (frame_id,) = struct.unpack_from("<I", payload)
                    frame = Frame(frame_id, 0, 0, b"", payload[4:].decode(errors="replace"))
                elif kind == b"E":
                    raise RuntimeError(payload.decode(errors="replace"))
                else:
                    raise RuntimeError(f"unexpected answer {kind!r}")
                with self._lock:
                    self._frame = frame
                    self.frames_received += 1
                    self._lock.notify_all()
        except Exception as error:  # noqa: BLE001 - the scan goes on without the image
            with self._lock:
                if not self._closing:
                    self.status = f"the frame server stopped: {error}"
                self._lock.notify_all()

    @staticmethod
    def _read(process: subprocess.Popen) -> tuple[bytes, bytes]:
        header = _read_exactly(process.stdout, 5)
        (length,) = struct.unpack("<I", header[1:])
        return header[:1], _read_exactly(process.stdout, length)


def _read_exactly(stream, count: int) -> bytes:
    data = b""
    while len(data) < count:
        chunk = stream.read(count - len(data))
        if not chunk:
            raise EOFError("it closed its output (see bmode_server.log in the run directory)")
        data += chunk
    return data
