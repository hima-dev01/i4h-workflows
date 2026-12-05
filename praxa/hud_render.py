"""The probe-force display as an RGBA image. No simulator imports.

The display is one figure and one meter: the measured force as the headline number, and a
bar on a 0 to 16 N scale whose track shows the comfortable band (green zone) and the hard
cap (red line), with a marker at the operator's target. State is never carried by colour
alone: a shape and a short label say the same thing.

Colours are the dark-surface status and ink values of the dataviz reference palette.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 640
HEIGHT = 226

SURFACE = (25, 25, 25)  # #191919
INK = (239, 239, 239)  # #efefef
INK_SECONDARY = (156, 156, 156)  # #9c9c9c
TRACK = (48, 48, 48)  # #303030
AXIS = (71, 71, 71)  # #474747
GOOD = (10, 172, 35)  # #0aac23
WARNING = (251, 179, 21)  # #fbb315
SERIOUS = (241, 138, 89)  # #f18a59
CRITICAL = (220, 60, 61)  # #dc3c3d
NEUTRAL = (156, 156, 156)

SCALE_MAX_N = 16.0
_PANEL_ALPHA = 224
_PAD = 22
_BAR_TOP = 132
_BAR_HEIGHT = 20
_BAR_LEFT = _PAD
_BAR_RIGHT = WIDTH - _PAD


@dataclass(frozen=True)
class HudState:
    """Everything the display shows."""

    force_n: float
    target_n: float
    mode: str
    """``APPROACH``, ``SEEK``, ``HOLD``, ``MANUAL``, ``RETRACT`` or ``SWEEP``; anything else is shown as given."""
    in_contact: bool = False
    tripped: bool = False
    trip_force_n: float = 0.0
    at_floor: bool = False
    band_low_n: float = 2.0
    band_high_n: float = 6.0
    hard_cap_n: float = 15.0
    show_target: bool = True
    """Whether a target force applies (it does not while a scripted motion runs without the controller)."""
    hint: str = ""
    """Bottom line, usually the key bindings."""

    def quantized(self) -> HudState:
        """The same state rounded to what the display can show, so unchanged frames can be skipped."""
        return HudState(
            force_n=round(self.force_n, 1),
            target_n=round(self.target_n, 2),
            mode=self.mode,
            in_contact=self.in_contact,
            tripped=self.tripped,
            trip_force_n=round(self.trip_force_n, 1),
            at_floor=self.at_floor,
            band_low_n=self.band_low_n,
            band_high_n=self.band_high_n,
            hard_cap_n=self.hard_cap_n,
            show_target=self.show_target,
            hint=self.hint,
        )


@dataclass(frozen=True)
class Status:
    """How the force compares with the band and the cap."""

    key: str
    label: str
    color: tuple[int, int, int]
    shape: str
    """``ring``, ``disc``, ``down``, ``up`` or ``square``."""


def force_status(state: HudState) -> Status:
    """Classify the force. The label names the zone; the shape repeats it without colour."""
    low, high, cap = state.band_low_n, state.band_high_n, state.hard_cap_n
    if state.force_n >= cap:
        return Status("over_cap", f"OVER {cap:g} N CAP", CRITICAL, "square")
    if state.tripped or state.mode == "RETRACT":
        # The force is back under the cap, but the trip stays on screen until it is acknowledged.
        return Status("cap_tripped", f"{cap:g} N CAP TRIPPED", CRITICAL, "square")
    if not state.in_contact and state.force_n < 0.05:
        return Status("no_contact", "NO CONTACT", NEUTRAL, "ring")
    if state.force_n < low:
        return Status("below_band", f"BELOW {low:g} N", WARNING, "down")
    if state.force_n <= high:
        return Status("in_band", f"IN BAND {low:g}–{high:g} N", GOOD, "disc")
    return Status("above_band", f"ABOVE {high:g} N", SERIOUS, "up")


def mode_line(state: HudState) -> str:
    """One sentence saying what the controller is doing."""
    if state.mode == "RETRACT":
        return f"RETRACTING · {state.hard_cap_n:g} N cap tripped at {state.trip_force_n:.1f} N"
    if state.tripped:
        return f"RETRACTED · cap tripped at {state.trip_force_n:.1f} N · press P to resume"
    if state.mode == "HOLD":
        if state.at_floor:
            return "AUTO-PRESSURE ON · lowest height reached, steer back over the phantom"
        return f"AUTO-PRESSURE ON · holding {state.target_n:.1f} N"
    if state.mode == "SEEK":
        if state.at_floor:
            return "AUTO-PRESSURE ON · no surface here, steer over the phantom"
        return "AUTO-PRESSURE ON · lowering to find the surface"
    if state.mode == "MANUAL":
        return "AUTO-PRESSURE OFF · manual height (Q up, E down)"
    if state.mode == "APPROACH":
        return "MOVING INTO POSITION over the phantom"
    if state.mode == "SWEEP":
        return "SCRIPTED SWEEP · no force control"
    return state.mode


def force_to_x(force_n: float) -> int:
    """Pixel column of a force on the meter."""
    fraction = min(max(force_n / SCALE_MAX_N, 0.0), 1.0)
    return int(round(_BAR_LEFT + fraction * (_BAR_RIGHT - _BAR_LEFT)))


def contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """WCAG 2 contrast ratio of two sRGB colours."""

    def luminance(color: tuple[int, int, int]) -> float:
        channels = []
        for value in color:
            c = value / 255.0
            channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@lru_cache(maxsize=16)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A sans face at ``size`` px: DejaVu Sans when matplotlib ships it, else Pillow's built-in."""
    try:
        import matplotlib  # noqa: PLC0415

        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)
    except Exception:  # noqa: BLE001 - any missing piece falls back to the built-in face
        return ImageFont.load_default(size=size)


def _blend(color: tuple[int, int, int], weight: float, base: tuple[int, int, int] = TRACK) -> tuple[int, int, int]:
    return tuple(int(round(base[i] + (color[i] - base[i]) * weight)) for i in range(3))


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, cx: float, cy: float, r: float, color) -> None:
    if shape == "ring":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)
    elif shape == "disc":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    elif shape == "down":
        draw.polygon(((cx - r, cy - r + 1), (cx + r, cy - r + 1), (cx, cy + r)), fill=color)
    elif shape == "up":
        draw.polygon(((cx - r, cy + r - 1), (cx + r, cy + r - 1), (cx, cy - r)), fill=color)
    else:
        draw.rectangle((cx - r + 1, cy - r + 1, cx + r - 1, cy + r - 1), fill=color)


@lru_cache(maxsize=8)
def _static_layer(band_low_n: float, band_high_n: float, hard_cap_n: float, hint: str) -> Image.Image:
    """Everything that does not change from frame to frame: panel, track, zones, scale, key hints."""
    image = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, WIDTH - 1, HEIGHT - 1), radius=12, fill=(*SURFACE, _PANEL_ALPHA))
    draw.text((_PAD, 14), "Probe contact force", font=_font(15), fill=INK_SECONDARY)

    top, bottom = _BAR_TOP, _BAR_TOP + _BAR_HEIGHT
    draw.rounded_rectangle((_BAR_LEFT, top, _BAR_RIGHT, bottom), radius=4, fill=TRACK)
    # Zones on the track: the band, and everything past the cap.
    draw.rectangle((force_to_x(band_low_n), top, force_to_x(band_high_n), bottom), fill=_blend(GOOD, 0.34))
    cap_x = force_to_x(hard_cap_n)
    draw.rectangle((cap_x, top, _BAR_RIGHT - 3, bottom), fill=_blend(CRITICAL, 0.42))
    draw.rectangle((cap_x - 1, top - 5, cap_x, bottom + 5), fill=CRITICAL)

    scale_font = _font(13)
    baseline = bottom + 9
    for value, text, anchor in (
        (0.0, "0", "la"),
        (band_low_n, f"{band_low_n:g}", "ma"),
        (band_high_n, f"{band_high_n:g}", "ma"),
        (hard_cap_n, f"{hard_cap_n:g} N cap", "ma"),
    ):
        x = force_to_x(value)
        if anchor == "ma":
            draw.rectangle((x, bottom + 2, x, bottom + 6), fill=AXIS)
        draw.text((x, baseline), text, font=scale_font, fill=INK_SECONDARY, anchor=anchor)
    band_mid = (force_to_x(band_low_n) + force_to_x(band_high_n)) / 2
    draw.text((band_mid, baseline), "target band", font=scale_font, fill=INK_SECONDARY, anchor="ma")
    if hint:
        draw.text((_PAD, HEIGHT - 26), hint, font=_font(12), fill=INK_SECONDARY)
    return image


def render_hud(state: HudState) -> np.ndarray:
    """Draw the display. Returns ``(HEIGHT, WIDTH, 4)`` uint8 RGBA."""
    image = _static_layer(state.band_low_n, state.band_high_n, state.hard_cap_n, state.hint).copy()
    draw = ImageDraw.Draw(image)
    status = force_status(state)

    # Headline number, in ink; the status chip beside it carries the colour.
    number = f"{max(state.force_n, 0.0):.1f}"
    number_font = _font(58, bold=True)
    draw.text((_PAD, 96), number, font=number_font, fill=INK, anchor="ls")
    number_width = draw.textlength(number, font=number_font)
    draw.text((_PAD + number_width + 8, 96), "N", font=_font(26), fill=INK_SECONDARY, anchor="ls")

    chip_font = _font(15, bold=True)
    label_width = draw.textlength(status.label, font=chip_font)
    chip_right = WIDTH - _PAD
    chip_left = chip_right - label_width - 34
    draw.rounded_rectangle((chip_left, 12, chip_right, 40), radius=14, fill=_blend(status.color, 0.22, SURFACE))
    _draw_shape(draw, status.shape, chip_left + 16, 26, 6, status.color)
    draw.text((chip_left + 28, 26), status.label, font=chip_font, fill=INK, anchor="lm")

    if state.show_target:
        draw.text((chip_right, 76), f"target {state.target_n:.1f} N", font=_font(20), fill=INK, anchor="rs")
    draw.text((chip_right, 100), mode_line(state), font=_font(13), fill=INK_SECONDARY, anchor="rs")

    # Meter fill: square at the zero end, rounded at the value end.
    top, bottom = _BAR_TOP, _BAR_TOP + _BAR_HEIGHT
    value_x = force_to_x(state.force_n)
    if value_x - _BAR_LEFT >= 2:
        inset_top, inset_bottom = top + 3, bottom - 3
        draw.rounded_rectangle((_BAR_LEFT, inset_top, value_x, inset_bottom), radius=4, fill=status.color)
        draw.rectangle((_BAR_LEFT, inset_top, min(_BAR_LEFT + 4, value_x), inset_bottom), fill=status.color)

    if state.show_target:
        # Target marker: a triangle above the track with a surface-coloured ring so it reads over any zone.
        x = force_to_x(state.target_n)
        draw.polygon(((x - 9, top - 14), (x + 9, top - 14), (x, top - 1)), fill=SURFACE)
        draw.polygon(((x - 6, top - 12), (x + 6, top - 12), (x, top - 3)), fill=INK)
        draw.rectangle((x - 1, top, x, bottom), fill=INK)
    return np.asarray(image, dtype=np.uint8)
