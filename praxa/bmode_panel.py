"""The B-mode panel: the ultrasound image with its labels, and what it shows when. No simulator imports.

:func:`render_panel` draws the picture; :class:`BModeFeed` is what the policy calls every
control step. It asks the frame server for an image of the probe's pose while the probe
touches the phantom, and says why there is no image when there is none.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from praxa.bmode import READY, STARTING, BModeClient, Frame, ImageScale
from praxa.bmode_geometry import ImageSides, image_sides, imaging_pose_in_mesh
from praxa.hud_render import INK, INK_SECONDARY, SURFACE, _font

#: Size of the frames the server sends, and so of the image area [pixels].
IMAGE_WIDTH = 380
IMAGE_HEIGHT = 268
_MARGIN = 10
_IMAGE_TOP = 34
WIDTH = IMAGE_WIDTH + 2 * _MARGIN
HEIGHT = _IMAGE_TOP + IMAGE_HEIGHT + 50

_IMAGE_BACKGROUND = (8, 8, 8)
_TICK = (156, 156, 156)

NO_CONTACT = "No contact: no image"
WAITING = "Starting the ultrasound simulator…"


@dataclass(frozen=True)
class PanelState:
    """Everything the panel shows."""

    frame: Frame | None = None
    """The image, or ``None`` to show ``message`` in its place."""
    message: str = ""
    scale: ImageScale | None = None
    sides: ImageSides | None = None


def depth_ticks(scale: ImageScale, height: int, step_mm: float = 50.0) -> list[tuple[int, int]]:
    """``(row, depth in cm)`` of the depth marks that fall inside an image ``height`` rows tall.

    Depth is measured from the transducer face, which has no mark of its own.
    """
    ticks = []
    depth_mm = step_mm
    while depth_mm <= scale.depth_mm:
        row = int(round(scale.face_row + depth_mm / scale.mm_per_pixel))
        if 0 <= row < height:
            ticks.append((row, int(round(depth_mm / 10.0))))
        depth_mm += step_mm
    return ticks


def panel_captions(scale: ImageScale, sides: ImageSides | None) -> list[tuple[str, object]]:
    """The lines under the image, each with its font."""
    first = f"{scale.frequency_mhz:g} MHz curved array · depth in cm"
    if sides is not None:
        first += f" · {sides.plane}"
    return [(first, _font(12)), ("Simulated from the phantom's organ meshes", _font(11))]


def render_panel(state: PanelState) -> np.ndarray:
    """The panel as an RGBA image, ``HEIGHT`` x ``WIDTH`` x 4."""
    panel = Image.new("RGBA", (WIDTH, HEIGHT), (*SURFACE, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((_MARGIN, 9), "Ultrasound image", font=_font(15), fill=INK_SECONDARY)
    draw.text((WIDTH - _MARGIN, 9), "simulated B-mode", font=_font(13), fill=INK_SECONDARY, anchor="ra")
    left, top = _MARGIN, _IMAGE_TOP
    box = (left, top, left + IMAGE_WIDTH - 1, top + IMAGE_HEIGHT - 1)
    draw.rectangle(box, fill=_IMAGE_BACKGROUND)

    frame = state.frame
    has_image = frame is not None and frame.pixels and frame.width > 0
    if has_image:
        image = Image.frombytes("L", (frame.width, frame.height), frame.pixels)
        if image.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
            image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR)
        panel.paste(image.convert("RGBA"), (left, top))
        if state.sides is not None:
            # The corners of a sector image are empty, so the side labels sit there.
            draw.text((left + 6, top + 5), state.sides.left, font=_font(13), fill=INK)
            draw.text((left + IMAGE_WIDTH - 6, top + 5), state.sides.right, font=_font(13), fill=INK, anchor="ra")
        if state.scale is not None:
            right = left + IMAGE_WIDTH - 1
            for row, depth_cm in depth_ticks(state.scale, IMAGE_HEIGHT):
                y = top + row
                draw.line((right - 7, y, right, y), fill=_TICK, width=1)
                draw.text((right - 10, y), f"{depth_cm}", font=_font(11), fill=_TICK, anchor="rm")
    else:
        message = state.message or (frame.note if frame is not None else "")
        draw.text(
            (left + IMAGE_WIDTH / 2, top + IMAGE_HEIGHT / 2), message, font=_font(15), fill=INK_SECONDARY, anchor="mm"
        )

    caption_y = top + IMAGE_HEIGHT + 8
    if state.scale is not None:
        for text, font in panel_captions(state.scale, state.sides if has_image else None):
            draw.text((_MARGIN, caption_y), text, font=font, fill=INK_SECONDARY)
            caption_y += 18
    return np.asarray(panel, dtype=np.uint8)


class BModeFeed:
    """Keeps the B-mode panel current. Call :meth:`update` once per control step."""

    def __init__(self, client: BModeClient, show: Callable[[np.ndarray], None] | None = None) -> None:
        """
        Args:
            client: The frame server's client. The feed closes it.
            show: Called with the panel image whenever it changes; ``None`` if nothing displays it.
        """
        self.client = client
        self._show = show
        self._shown: tuple | None = None
        self._sides: ImageSides | None = None
        self._last_pose: tuple | None = None
        self._asked_this_contact = False
        self._first_id_of_contact = 0
        self.panel: np.ndarray | None = None
        """The panel as last drawn."""
        self.redraws = 0

    def update(self, *, in_contact: bool, tcp_position_b, tcp_quat_b, phantom_center_b, phantom_yaw_rad: float) -> None:
        """Ask for an image of the present probe pose and draw whatever is ready.

        Args:
            in_contact: Whether the probe touches the phantom. Without contact there is no image.
            tcp_position_b: Probe tip position in the robot base frame [m].
            tcp_quat_b: Probe tip orientation there, ``(x, y, z, w)``.
            phantom_center_b: Position of the phantom's root in the robot base frame [m].
            phantom_yaw_rad: The phantom's turn about the vertical axis.
        """
        client = self.client
        if not in_contact:
            self._asked_this_contact = False
        elif client.status == READY:
            pose = imaging_pose_in_mesh(tcp_position_b, tcp_quat_b, phantom_center_b, phantom_yaw_rad)
            self._sides = image_sides(pose.lateral)
            # Poses closer than a tenth of a millimetre give the same picture.
            rounded = (
                tuple(round(value, 1) for value in pose.position_mm),
                tuple(round(value, 3) for row in pose.rotation for value in row),
            )
            if rounded != self._last_pose or not self._asked_this_contact:
                request_id = client.request(pose, self._sides.mirror)
                if not self._asked_this_contact:
                    # Images asked for during an earlier contact are stale from here on.
                    self._first_id_of_contact = request_id
                self._asked_this_contact = True
                self._last_pose = rounded

        if not client.usable:
            state = PanelState(message="No image: the ultrasound simulator stopped", scale=client.scale)
        elif not in_contact:
            state = PanelState(message=NO_CONTACT, scale=client.scale)
        elif client.status == STARTING:
            state = PanelState(message=WAITING)
        else:
            frame = client.latest()
            if frame is None or frame.frame_id < self._first_id_of_contact:
                # Asked for, not back yet: an empty picture for the step or two that takes.
                state = PanelState(scale=client.scale)
            else:
                state = PanelState(frame=frame, scale=client.scale, sides=self._sides)
        self._draw(state)

    def _draw(self, state: PanelState) -> None:
        frame = state.frame
        key = (
            frame.frame_id if frame is not None else None,
            state.message,
            state.sides,
            state.scale is not None,
        )
        if key == self._shown:
            return
        self._shown = key
        self.panel = render_panel(state)
        self.redraws += 1
        if self._show is not None:
            self._show(self.panel)

    def save(self, path: str | Path) -> bool:
        """Write the panel as last drawn to a PNG file. Returns whether there was one to write."""
        if self.panel is None:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.panel, "RGBA").save(path)
        return True

    def close(self) -> None:
        self.client.close()
