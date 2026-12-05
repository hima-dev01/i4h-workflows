"""CPU tests of the B-mode image: registration, the frame server's own arithmetic, the client and the panel."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from praxa import bmode_server as server
from praxa.bmode import READY, STARTING, BModeClient, Frame, ImageScale
from praxa.bmode_geometry import ImagingPose, image_sides, imaging_pose_in_mesh, rotation_from_quat, yaw_rotation
from praxa.bmode_panel import (
    HEIGHT,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NO_CONTACT,
    WAITING,
    WIDTH,
    BModeFeed,
    PanelState,
    depth_ticks,
    panel_captions,
    render_panel,
)

FAKE_SERVER = Path(__file__).with_name("fake_bmode_server.py")

# The stock scene: the phantom at (0.6, 0, 0.09) turned half round, the probe pointing straight down.
PHANTOM_CENTER = (0.6, 0.0, 0.09)
PHANTOM_YAW = math.pi
PROBE_DOWN = (0.0, 1.0, 0.0, 0.0)


def fake(*options: str) -> BModeClient:
    return BModeClient([sys.executable, str(FAKE_SERVER), *options])


def wait_until(condition, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def pose_at(x_mm: float = 0.0) -> ImagingPose:
    return ImagingPose((x_mm, -100.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))


# -- registration ---------------------------------------------------------------------------


def test_the_probe_over_the_stock_phantom_lands_on_the_front_of_the_body():
    # 30 mm further from the robot, 50 mm to its right, 100 mm above the phantom's root.
    pose = imaging_pose_in_mesh((0.63, -0.05, 0.19), PROBE_DOWN, PHANTOM_CENTER, PHANTOM_YAW)
    # Toward the patient's right (-x), in front of the body (-y), toward the head (+z).
    assert pose.position_mm == pytest.approx((-30.0, -100.0, 50.0), abs=1e-6)
    assert pose.beam == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)  # front to back
    assert pose.lateral == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)  # the array lies along the body
    assert np.linalg.det(np.array(pose.rotation)) == pytest.approx(1.0)


def test_the_pose_in_the_body_does_not_depend_on_where_the_phantom_lies():
    reference = imaging_pose_in_mesh((0.63, -0.05, 0.19), PROBE_DOWN, PHANTOM_CENTER, PHANTOM_YAW)
    # Move and turn phantom and probe together.
    turn = 0.4
    center = np.array((0.55, 0.08, 0.09))
    carried = center + yaw_rotation(turn) @ (np.array((0.63, -0.05, 0.19)) - np.array(PHANTOM_CENTER))
    half = turn / 2.0
    # The probe's orientation with the same turn applied: q_turn * q_probe for q_probe = (0, 1, 0, 0).
    quat = (-math.sin(half), math.cos(half), 0.0, 0.0)
    assert rotation_from_quat(quat) == pytest.approx(yaw_rotation(turn) @ rotation_from_quat(PROBE_DOWN), abs=1e-9)
    moved = imaging_pose_in_mesh(carried, quat, center, PHANTOM_YAW + turn)
    assert moved.position_mm == pytest.approx(reference.position_mm, abs=1e-6)
    assert np.array(moved.rotation) == pytest.approx(np.array(reference.rotation), abs=1e-9)


def test_a_longitudinal_image_has_the_head_on_the_left():
    toward_head = image_sides((0.0, 0.0, 1.0))
    assert (toward_head.plane, toward_head.left, toward_head.right) == ("longitudinal", "head", "feet")
    assert toward_head.mirror  # unmirrored, the array's direction is on the right
    assert not image_sides((0.1, 0.0, -1.0)).mirror


def test_a_transverse_image_has_the_patients_right_on_the_left():
    toward_patients_left = image_sides((1.0, 0.0, 0.2))
    assert toward_patients_left.plane == "transverse"
    assert (toward_patients_left.left, toward_patients_left.right) == ("patient's right", "patient's left")
    assert not toward_patients_left.mirror
    assert image_sides((-1.0, 0.0, 0.2)).mirror


def test_the_stock_probe_pose_gives_a_longitudinal_image():
    pose = imaging_pose_in_mesh((0.6, 0.0, 0.19), PROBE_DOWN, PHANTOM_CENTER, PHANTOM_YAW)
    sides = image_sides(pose.lateral)
    assert sides.plane == "longitudinal" and sides.mirror


# -- the frame server's arithmetic ----------------------------------------------------------


def dome(spacing: float = 1.0) -> np.ndarray:
    """A body whose front is a dome: y = -100 at the middle, rising 0.002 mm per mm squared away from it."""
    x, z = np.meshgrid(np.arange(-60.0, 60.0 + spacing, spacing), np.arange(-80.0, 80.0 + spacing, spacing))
    front = -100.0 + 0.002 * (x**2 + z**2)
    back = np.full_like(front, 80.0)
    return np.concatenate(
        [np.stack([x.ravel(), front.ravel(), z.ravel()], 1), np.stack([x.ravel(), back.ravel(), z.ravel()], 1)]
    )


def test_the_skin_map_follows_the_front_of_the_body():
    skin = server.SkinMap(dome())
    assert skin.front_y(0.0, 0.0) == pytest.approx(-100.0, abs=0.05)
    assert skin.front_y(30.0, -40.0) == pytest.approx(-100.0 + 0.002 * 2500.0, abs=0.3)
    assert math.isnan(skin.front_y(200.0, 0.0))
    assert math.isnan(skin.front_y(0.0, -300.0))


def test_the_probe_is_put_on_the_skin_along_its_beam():
    skin = server.SkinMap(dome())
    # Hovering 30 mm in front of the skin, and sunk 15 mm into it: both end up 2 mm in front of it.
    for y in (-126.0, -81.0):
        on_skin = skin.on_skin((20.0, y, 10.0), (0.0, 1.0, 0.0), gel_mm=2.0)
        assert on_skin[[0, 2]] == pytest.approx((20.0, 10.0))
        assert on_skin[1] == pytest.approx(-100.0 + 0.002 * 500.0 - 2.0, abs=0.2)
    # A tilted beam: the point found lies on the skin and on the beam's line.
    beam = np.array((0.3, 0.9, 0.2)) / np.linalg.norm((0.3, 0.9, 0.2))
    start = np.array((5.0, -130.0, -5.0))
    on_skin = skin.on_skin(start, beam, gel_mm=0.0)
    assert on_skin[1] == pytest.approx(skin.front_y(on_skin[0], on_skin[2]), abs=0.05)
    assert np.cross(on_skin - start, beam) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_there_is_no_image_beside_the_body_or_looking_away_from_it():
    skin = server.SkinMap(dome())
    assert skin.on_skin((150.0, -120.0, 0.0), (0.0, 1.0, 0.0)) is None
    assert skin.on_skin((0.0, -120.0, 0.0), (0.0, -1.0, 0.0)) is None
    assert skin.on_skin((0.0, -120.0, 0.0), (1.0, 0.0, 0.0)) is None


def test_euler_angles_rebuild_the_rotation_in_the_simulators_order():
    def rotation(rx, ry, rz):
        cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
        about_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        about_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return about_z @ about_y @ about_x

    for angles in ((0.3, -0.5, 1.1), (-2.0, 0.9, -2.8), (0.0, 0.0, 0.0), (math.pi / 2, 0.2, -math.pi / 2)):
        again = server.euler_from_rotation(rotation(*angles))
        assert rotation(*again) == pytest.approx(rotation(*angles), abs=1e-6)


def test_echo_levels_become_grey_levels():
    echo = np.array([[0.0, -30.0, -60.0], [-90.0, -3.4e38, np.nan]], dtype=np.float32)
    assert server.to_grey(echo).tolist() == [[255, 128, 0], [0, 0, 0]]


def test_resizing_keeps_levels_and_layout():
    flat = server.resize(np.full((50, 40), 77, dtype=np.uint8), 30, 20)
    assert flat.shape == (20, 30) and set(flat.ravel().tolist()) == {77}
    ramp = np.tile(np.linspace(0, 255, 500).astype(np.uint8), (500, 1))
    small = server.resize(ramp, 380, 268)
    assert small.shape == (268, 380)
    assert np.all(np.diff(small[100].astype(int)) >= 0)  # still dark on the left, bright on the right
    assert small[100, 0] <= 2 and small[100, -1] >= 253


def test_the_organ_list_names_the_skin():
    assert server.SKIN in [name for name, _ in server.ORGANS]


# -- the client -----------------------------------------------------------------------------


def test_the_client_gets_frames_for_the_poses_it_asks_about():
    client = fake()
    try:
        assert client.status == STARTING or client.status == READY
        first = client.request(pose_at(), mirror=False)
        frame = client.wait_for(first, 5.0)
        assert client.status == READY
        assert client.scale == ImageScale(4, 3, 0.7, 0.5, 180.0, 2.5)
        assert (frame.frame_id, frame.width, frame.height) == (first, 4, 3)
        assert frame.pixels == bytes([first]) * 12
        mirrored = client.wait_for(client.request(pose_at(), mirror=True), 5.0)
        assert mirrored.pixels == bytes([255]) * 12
    finally:
        client.close()
    assert client.status == "stopped"


def test_only_the_newest_pose_is_rendered_when_the_server_is_slower_than_the_steps():
    client = fake("--delay", "0.05")
    try:
        assert wait_until(lambda: client.status == READY)
        started = time.monotonic()
        for _ in range(200):
            last = client.request(pose_at())
        # Asking never waits for the server.
        assert time.monotonic() - started < 0.5
        frame = client.wait_for(last, 5.0)
        assert frame is not None and frame.frame_id == last
        assert client.frames_received <= 3
    finally:
        client.close()


def test_a_pose_beside_the_body_gives_a_frame_without_a_picture():
    client = fake("--outside-below", "0")
    try:
        frame = client.wait_for(client.request(pose_at(-10.0)), 5.0)
        assert frame.pixels == b"" and "not over the body" in frame.note
        assert client.wait_for(client.request(pose_at(10.0)), 5.0).pixels
    finally:
        client.close()


def test_a_server_that_dies_is_reported_and_asking_stays_harmless():
    client = fake("--fail-after", "1")
    try:
        assert client.wait_for(client.request(pose_at()), 5.0) is not None
        client.request(pose_at(1.0))
        assert wait_until(lambda: not client.usable)
        assert "stopped" in client.status
        client.request(pose_at(2.0))  # no exception, nothing happens
        assert client.latest().frame_id == 1
    finally:
        client.close()


def test_a_server_that_cannot_get_ready_says_why():
    client = fake("--error", "FileNotFoundError: missing organ meshes")
    try:
        assert wait_until(lambda: not client.usable)
        assert "missing organ meshes" in client.status
    finally:
        client.close()


def test_a_server_that_cannot_be_started_is_reported():
    client = BModeClient(["/nonexistent/python", "server.py"])
    assert not client.usable and "could not start" in client.status
    client.request(pose_at())
    client.close()


# -- the panel ------------------------------------------------------------------------------

SCALE = ImageScale(IMAGE_WIDTH, IMAGE_HEIGHT, 0.704, 12.5, 180.0, 2.5)


def test_the_panel_shows_the_image_with_sides_and_depth_marks():
    white = Frame(1, IMAGE_WIDTH, IMAGE_HEIGHT, bytes([255]) * (IMAGE_WIDTH * IMAGE_HEIGHT))
    sides = image_sides((0.0, 0.0, 1.0))
    panel = render_panel(PanelState(frame=white, scale=SCALE, sides=sides))
    assert panel.shape == (HEIGHT, WIDTH, 4) and panel.dtype == np.uint8
    assert np.all(panel[..., 3] == 255)
    # The middle of the image area is the frame; the labels and marks darken some of its pixels.
    assert panel[34 + IMAGE_HEIGHT // 2, 10 + IMAGE_WIDTH // 2, :3].tolist() == [255, 255, 255]
    plain = render_panel(PanelState(frame=white, scale=SCALE))
    assert np.any(panel != plain)  # the side labels
    assert np.any(plain[34 : 34 + IMAGE_HEIGHT, 10 : 10 + IMAGE_WIDTH, :3] != 255)  # the depth marks


def test_depth_marks_are_measured_from_the_transducer_face():
    ticks = depth_ticks(SCALE, IMAGE_HEIGHT)
    assert [depth for _, depth in ticks] == [5, 10, 15]
    assert ticks[0][0] == pytest.approx(12.5 + 50.0 / 0.704, abs=1.0)
    assert ticks[1][0] - ticks[0][0] == pytest.approx(50.0 / 0.704, abs=1.0)


def test_the_captions_fit_the_panel():
    from PIL import Image, ImageDraw

    draw = ImageDraw.Draw(Image.new("RGBA", (WIDTH, HEIGHT)))
    for sides in (image_sides((0.0, 0.0, 1.0)), image_sides((1.0, 0.0, 0.0))):
        for text, font in panel_captions(SCALE, sides):
            assert draw.textlength(text, font=font) <= WIDTH - 20, text


def test_the_panel_says_why_there_is_no_image():
    no_contact = render_panel(PanelState(message=NO_CONTACT, scale=SCALE))
    waiting = render_panel(PanelState(message=WAITING))
    assert no_contact.shape == waiting.shape == (HEIGHT, WIDTH, 4)
    area = (slice(34, 34 + IMAGE_HEIGHT), slice(10, 10 + IMAGE_WIDTH))
    assert np.any(no_contact[area] != waiting[area])
    # No picture: the image area is dark apart from the words.
    assert np.mean(no_contact[area][..., :3]) < 20


def feed_update(feed: BModeFeed, in_contact: bool, x: float = 0.6) -> None:
    feed.update(
        in_contact=in_contact,
        tcp_position_b=(x, 0.0, 0.19),
        tcp_quat_b=PROBE_DOWN,
        phantom_center_b=PHANTOM_CENTER,
        phantom_yaw_rad=PHANTOM_YAW,
    )


def test_the_feed_shows_an_image_only_while_the_probe_touches():
    shown = []
    client = fake()
    feed = BModeFeed(client, shown.append)
    try:
        assert wait_until(lambda: client.status == READY)
        feed_update(feed, in_contact=False)
        assert len(shown) == 1 and client.frames_received == 0
        feed_update(feed, in_contact=False)
        assert len(shown) == 1  # nothing changed, nothing redrawn

        feed_update(feed, in_contact=True)
        assert wait_until(lambda: client.frames_received == 1)
        feed_update(feed, in_contact=True)
        with_image = shown[-1]
        assert with_image[34 + IMAGE_HEIGHT // 2, 10 + IMAGE_WIDTH // 2, 0] == 255  # the mirrored fake frame
        # The same pose again asks for nothing new; a new pose does.
        feed_update(feed, in_contact=True)
        assert client.frames_received == 1
        feed_update(feed, in_contact=True, x=0.61)
        assert wait_until(lambda: client.frames_received == 2)

        feed_update(feed, in_contact=False)
        assert np.mean(shown[-1][34 : 34 + IMAGE_HEIGHT, 10 : 10 + IMAGE_WIDTH, :3]) < 20
    finally:
        feed.close()


def test_a_new_contact_does_not_show_the_image_of_the_last_one():
    shown = []
    client = fake("--delay", "0.2")
    feed = BModeFeed(client, shown.append)
    try:
        assert wait_until(lambda: client.status == READY)
        feed_update(feed, in_contact=True)
        assert wait_until(lambda: client.frames_received == 1)
        feed_update(feed, in_contact=True)
        assert shown[-1][34 + IMAGE_HEIGHT // 2, 10 + IMAGE_WIDTH // 2, 0] == 255
        feed_update(feed, in_contact=False)
        # Touching again somewhere else: until the new image is in, the old one is not shown.
        feed_update(feed, in_contact=True, x=0.65)
        assert shown[-1][34 + IMAGE_HEIGHT // 2, 10 + IMAGE_WIDTH // 2, 0] < 20
        assert wait_until(lambda: client.frames_received == 2)
        feed_update(feed, in_contact=True, x=0.65)
        assert shown[-1][34 + IMAGE_HEIGHT // 2, 10 + IMAGE_WIDTH // 2, 0] == 255
    finally:
        feed.close()


def test_the_feed_keeps_going_when_the_server_is_gone(tmp_path):
    shown = []
    client = fake("--fail-after", "0")
    feed = BModeFeed(client, shown.append)
    try:
        assert wait_until(lambda: client.status == READY)
        feed_update(feed, in_contact=True)
        assert wait_until(lambda: not client.usable)
        feed_update(feed, in_contact=True)
        feed_update(feed, in_contact=False)
        assert feed.redraws >= 2
        assert feed.save(tmp_path / "shots" / "panel.png")
        assert (tmp_path / "shots" / "panel.png").stat().st_size > 500
    finally:
        feed.close()
