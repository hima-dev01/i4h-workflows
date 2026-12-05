"""CPU tests of the force display's picture, the CSV log and the phantom box."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from praxa import hud_render
from praxa.hud_render import HudState, force_status, force_to_x, mode_line, render_hud
from praxa.phantom import PhantomBox
from praxa.run_log import FIELDS, RunLog


def state(force_n: float, **kwargs) -> HudState:
    kwargs.setdefault("in_contact", force_n > 0.3)
    return HudState(force_n=force_n, target_n=kwargs.pop("target_n", 4.0), mode=kwargs.pop("mode", "HOLD"), **kwargs)


@pytest.mark.parametrize(
    ("force_n", "key"),
    [
        (0.0, "no_contact"),
        (1.0, "below_band"),
        (2.0, "in_band"),
        (4.0, "in_band"),
        (6.0, "in_band"),
        (6.1, "above_band"),
    ]
    + [(14.9, "above_band"), (15.0, "over_cap"), (22.0, "over_cap")],
)
def test_force_zones(force_n, key):
    assert force_status(state(force_n)).key == key


def test_every_zone_has_its_own_shape_and_label():
    statuses = [force_status(state(force)) for force in (0.0, 1.0, 4.0, 8.0, 16.0)]
    statuses.append(force_status(state(0.0, tripped=True)))
    assert len({status.shape for status in statuses[:5]}) == 5
    assert len({status.label for status in statuses}) == 6


def test_a_latched_trip_stays_on_screen_after_the_force_is_gone():
    latched = state(0.0, mode="MANUAL", tripped=True, trip_force_n=15.6)
    assert force_status(latched).key == "cap_tripped"
    assert "15.6" in mode_line(latched) and "press P" in mode_line(latched)
    assert force_status(state(3.0, mode="RETRACT", tripped=True)).key == "cap_tripped"


def test_mode_lines_say_what_is_happening():
    assert "holding 5.5 N" in mode_line(state(5.4, target_n=5.5))
    assert "lowering" in mode_line(state(0.0, mode="SEEK"))
    assert "steer over the phantom" in mode_line(state(0.0, mode="SEEK", at_floor=True))
    assert "OFF" in mode_line(state(0.0, mode="MANUAL"))
    assert "MOVING" in mode_line(state(0.0, mode="APPROACH"))
    assert "SWEEP" in mode_line(state(0.0, mode="SWEEP"))


def test_picture_shape_and_meter_fill():
    image = render_hud(state(4.0))
    assert image.shape == (hud_render.HEIGHT, hud_render.WIDTH, 4)
    assert image.dtype == np.uint8
    row = hud_render._BAR_TOP + hud_render._BAR_HEIGHT // 2
    # Filled in the in-band colour up to the value, band zone beyond it, bare track after the band.
    assert tuple(image[row, force_to_x(2.0), :3]) == hud_render.GOOD
    beyond = image[row, force_to_x(5.0), :3].astype(int)
    assert beyond[1] > beyond[0] + 20 and tuple(beyond) != hud_render.GOOD
    assert tuple(image[row, force_to_x(10.0), :3]) == hud_render.TRACK


def test_meter_scale_puts_the_band_and_the_cap_in_order():
    assert force_to_x(0.0) < force_to_x(2.0) < force_to_x(6.0) < force_to_x(15.0) < force_to_x(16.0)
    assert force_to_x(99.0) == force_to_x(16.0)
    assert force_to_x(-1.0) == force_to_x(0.0)


def test_target_marker_follows_the_dial():
    row = hud_render._BAR_TOP - 8
    low, high = render_hud(state(4.0, target_n=3.0)), render_hud(state(4.0, target_n=9.0))
    assert tuple(low[row, force_to_x(3.0), :3]) == hud_render.INK
    assert tuple(high[row, force_to_x(9.0), :3]) == hud_render.INK
    assert tuple(high[row, force_to_x(3.0), :3]) != hud_render.INK
    hidden = render_hud(state(4.0, target_n=3.0, show_target=False))
    assert tuple(hidden[row, force_to_x(3.0), :3]) != hud_render.INK


def test_unchanged_frames_compare_equal_after_rounding():
    assert state(4.04).quantized() == state(3.96).quantized()
    assert state(4.04).quantized() != state(4.06).quantized()


def test_colours_are_legible_on_the_panel():
    assert hud_render.contrast_ratio(hud_render.INK, hud_render.SURFACE) >= 7.0
    assert hud_render.contrast_ratio(hud_render.INK_SECONDARY, hud_render.SURFACE) >= 4.5
    for color in (hud_render.GOOD, hud_render.WARNING, hud_render.SERIOUS, hud_render.CRITICAL):
        assert hud_render.contrast_ratio(color, hud_render.SURFACE) >= 3.0


def test_log_rows_are_on_disk_as_they_are_written(tmp_path):
    log = RunLog(tmp_path / "run" / "force_log.csv")
    log.write(time_s=0.02, probe_z_m=0.186, force_n=4.0, target_force_n=4.0, mode="HOLD", in_band=True, tripped=False)
    log.write(time_s=0.04, force_n=4.125, target_force_n="", mode="SWEEP", in_band=False)
    # Read before closing: a run that is killed must not lose rows.
    with log.path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(FIELDS)
    assert FIELDS[:10] == (
        "time_s",
        "probe_x_m",
        "probe_y_m",
        "probe_z_m",
        "probe_qx",
        "probe_qy",
        "probe_qz",
        "probe_qw",
        "force_n",
        "target_force_n",
    )
    assert rows[0]["time_s"] == "0.020000" and rows[0]["force_n"] == "4.000000"
    assert rows[0]["in_band"] == "1" and rows[0]["tripped"] == "0" and rows[0]["mode"] == "HOLD"
    assert rows[1]["target_force_n"] == "" and rows[1]["probe_x_m"] == ""
    assert log.rows == 2
    log.close()
    log.write(time_s=0.06)  # ignored after close
    assert log.rows == 2


def test_log_describes_its_columns_and_rejects_unknown_ones(tmp_path):
    log = RunLog(tmp_path / "force_log.csv")
    described = (tmp_path / "force_log.columns.txt").read_text().splitlines()
    assert [line.split(":")[0] for line in described] == list(FIELDS)
    with pytest.raises(ValueError):
        log.write(time_s=0.0, altitude=1.0)
    log.close()


def test_phantom_box_top_and_footprint():
    box = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=0.0, half_extents=(0.127, 0.150, 0.101))
    assert box.top_z == pytest.approx(0.191)
    assert box.clamp_xy(0.62, -0.05, 0.03) == pytest.approx((0.62, -0.05))
    assert box.clamp_xy(0.9, 0.5, 0.03) == pytest.approx((0.6 + 0.097, 0.12))
    assert box.clamp_xy(0.0, -0.5, 0.03) == pytest.approx((0.6 - 0.097, -0.12))


def test_keep_inside_stops_a_move_at_the_rectangle_and_never_pulls_a_point_in():
    box = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=math.pi, half_extents=(0.127, 0.150, 0.101))
    widths = (0.05, 0.12)
    assert box.keep_inside(0.62, 0.03, (0.6, 0.0), widths) == pytest.approx((0.62, 0.03))
    assert box.keep_inside(0.70, 0.20, (0.6, 0.0), widths) == pytest.approx((0.65, 0.12))
    # From outside: it may stay or come in along each axis, but not go further out.
    assert box.keep_inside(0.40, 0.00, (0.40, 0.0), widths) == pytest.approx((0.40, 0.0))
    assert box.keep_inside(0.39, 0.00, (0.40, 0.0), widths) == pytest.approx((0.40, 0.0))
    assert box.keep_inside(0.45, 0.30, (0.40, 0.0), widths) == pytest.approx((0.45, 0.12))
    quarter = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=math.pi / 2, half_extents=(0.127, 0.150, 0.101))
    # Turned a quarter: the narrow side of the rectangle now lies along y.
    assert quarter.keep_inside(0.9, 0.5, (0.6, 0.0), widths) == pytest.approx((0.72, 0.05))


def test_phantom_footprint_turns_with_the_phantom():
    quarter = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=math.pi / 2, half_extents=(0.127, 0.150, 0.101))
    # Turned a quarter: the long side now lies along x.
    assert quarter.clamp_xy(0.9, 0.5, 0.0) == pytest.approx((0.75, 0.127))
    half = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=math.pi, half_extents=(0.127, 0.150, 0.101))
    assert half.clamp_xy(0.9, 0.5, 0.0) == pytest.approx((0.727, 0.150))
    diagonal = PhantomBox(center=(0.0, 0.0, 0.0), yaw_rad=math.pi / 4, half_extents=(0.1, 0.1, 0.1))
    assert diagonal.clamp_xy(1.0, 0.0, 0.0) == pytest.approx((math.sqrt(0.02), 0.0))
