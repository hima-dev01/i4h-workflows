"""CPU tests of the teleoperation logic: approach, steering, and the whole scripted session."""

from __future__ import annotations

import math

import pytest

from praxa.operator_input import OperatorCommand, ScriptedOperator
from praxa.phantom import PhantomBox
from praxa.scripts import SCRIPTS, script_steps
from praxa.teleop_core import TeleopConfig, TeleopCore
from praxa.tests.plant import DT, PHANTOM, START, Probe

IDLE = OperatorCommand()


def drive(core: TeleopCore, probe: Probe, seconds: float, command: OperatorCommand = IDLE, known_give: float = 1.0):
    """Run the session on the model. ``known_give`` is the share of the arm's give the policy reports."""
    outputs = []
    for _ in range(round(seconds / DT)):
        give = (probe.give[0] * known_give, probe.give[1] * known_give)
        out = core.step(position=probe.position, force_n=probe.force, dt=DT, command=command, side_give=give)
        probe.step(out.target_position)
        outputs.append(out)
    return outputs


def operating(cfg: TeleopConfig | None = None) -> tuple[TeleopCore, Probe]:
    """A session that has approached, touched down and settled on the target force."""
    core = TeleopCore(cfg)
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    drive(core, probe, 14.0)
    assert core.operating
    return core, probe


def test_approach_carries_the_probe_over_the_phantom_then_hands_over():
    core = TeleopCore()
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    outputs = drive(core, probe, 6.0)

    assert outputs[0].mode == "APPROACH" and not outputs[0].operating
    handover = next(i for i, out in enumerate(outputs) if out.operating)
    assert 2.5 < handover * DT < 5.0
    # It never dips below the hover height on the way, so it cannot clip the phantom.
    hover = PHANTOM.top_z + core.cfg.approach_clearance_m
    assert min(out.target_position[2] for out in outputs[:handover]) >= hover - 1e-9
    assert outputs[handover].mode == "SEEK"
    assert math.dist(probe.position[:2], PHANTOM.center[:2]) < 0.006


def test_approach_speed_is_limited():
    core = TeleopCore()
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    outputs = drive(core, probe, 2.0)
    steps = [math.dist(a.target_position, b.target_position) for a, b in zip(outputs, outputs[1:], strict=False)]
    assert max(steps) <= core.cfg.approach_speed_mps * DT + 1e-9


def test_approach_from_below_the_hover_height_rises_first():
    core = TeleopCore()
    probe = Probe(start=(0.40, 0.10, 0.15), surface=0.0)
    core.start_episode(probe.position, PHANTOM)
    outputs = drive(core, probe, 1.0)
    hover = PHANTOM.top_z + core.cfg.approach_clearance_m
    below = [out for out in outputs if out.target_position[2] < hover - 1e-6]
    assert below, "the target should climb for a while"
    assert all(out.target_position[:2] == pytest.approx((0.40, 0.10)) for out in below)


def test_contact_during_the_approach_stops_the_probe_with_auto_pressure_off():
    core = TeleopCore()
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    drive(core, probe, 1.0)
    out = core.step(position=probe.position, force_n=2.0, dt=DT, command=IDLE)
    assert out.operating and core.stopped_by_contact
    assert out.mode == "MANUAL"
    # It stops where it is: still short of the phantom, and not pulled over it.
    assert out.target_position == pytest.approx(probe.position)
    # From there the operator steers it, a leash length at most ahead of the probe.
    for _ in range(100):
        out = core.step(position=probe.position, force_n=0.0, dt=DT, command=OperatorCommand(steer_x=1.0))
    assert out.steer_target[0] - probe.position[0] == pytest.approx(core.cfg.steer_leash_m)


def test_the_dial_works_during_the_approach_but_nothing_else_does():
    core = TeleopCore()
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    before = core.step(position=probe.position, force_n=0.0, dt=DT, command=IDLE).target_position
    command = OperatorCommand(steer_y=1.0, height=-1.0, dial_clicks=2, toggle_auto=True)
    out = core.step(position=probe.position, force_n=0.0, dt=DT, command=command)
    assert out.target_n == 5.0
    assert out.mode == "APPROACH"
    # The target went on along the straight line to the hover point.
    assert math.dist(out.target_position, before) == pytest.approx(core.cfg.approach_speed_mps * DT)


def test_auto_pressure_touches_down_and_holds_after_the_approach():
    core, probe = operating()
    assert core.controller.mode.value == "HOLD"
    assert probe.force == pytest.approx(4.0, abs=0.05)


def test_manual_start_leaves_the_probe_hovering():
    core, probe = operating(TeleopConfig(auto_start=False))
    assert core.controller.mode.value == "MANUAL"
    assert probe.force == 0.0
    assert probe.position[2] == pytest.approx(PHANTOM.top_z + core.cfg.approach_clearance_m, abs=0.005)


def test_steering_moves_the_probe_sideways_and_stops_when_the_key_is_released():
    core, probe = operating()
    y0 = probe.y
    drive(core, probe, 2.0, OperatorCommand(steer_y=1.0))
    released_at = probe.y
    # The arm trails its target: about 6 mm short of 60 mm at the moment of release.
    assert released_at - y0 == pytest.approx(0.03 * 2.0 - 0.006, abs=0.003)
    drive(core, probe, 3.0)
    # It stops within the stop lead of where it was, not where the target had run ahead to.
    assert probe.y - released_at == pytest.approx(core.cfg.steer_stop_lead_m, abs=0.0005)
    settled = probe.y
    drive(core, probe, 1.0)
    assert probe.y == pytest.approx(settled, abs=1e-4)
    assert probe.force == pytest.approx(4.0, abs=0.1)


def test_reversing_a_steering_key_turns_the_probe_round_at_once():
    core, probe = operating()
    drive(core, probe, 2.0, OperatorCommand(steer_y=1.0))
    turned_at = probe.y
    outputs = drive(core, probe, 0.5, OperatorCommand(steer_y=-1.0))
    # No coasting on: the target is behind the probe within two steps of the reversal.
    assert outputs[1].steer_target[1] < turned_at + core.cfg.steer_stop_lead_m
    assert probe.y < turned_at - 0.005


def test_releasing_one_key_of_two_stops_that_axis_only():
    core, probe = operating()
    drive(core, probe, 2.0, OperatorCommand(steer_x=1.0, steer_y=1.0))
    x_released = probe.x
    y_before = probe.y
    drive(core, probe, 1.0, OperatorCommand(steer_y=1.0))
    assert probe.x - x_released == pytest.approx(core.cfg.steer_stop_lead_m, abs=0.0005)
    assert probe.y - y_before > 0.02


def test_pressing_harder_does_not_move_the_probe_off_its_sideways_target():
    core = TeleopCore()
    # 1.5 mm per newton: 6 mm aside at 4 N and 15 mm at 10 N if nothing is done about it.
    probe = Probe(give_m_per_n=0.0015)
    core.start_episode(probe.position, PHANTOM)
    drive(core, probe, 14.0)
    out = drive(core, probe, 6.0)[-1]
    assert probe.force == pytest.approx(4.0, abs=0.1)
    assert probe.y == pytest.approx(out.steer_target[1], abs=0.0002)
    # The arm is aimed the other way by the give.
    assert out.steer_target[1] - out.target_position[1] == pytest.approx(0.006, abs=0.0003)
    core.step(position=probe.position, force_n=probe.force, dt=DT, command=OperatorCommand(dial_clicks=12))
    out = drive(core, probe, 6.0)[-1]
    assert probe.force == pytest.approx(10.0, abs=0.1)
    assert probe.y == pytest.approx(out.steer_target[1], abs=0.0002)
    # And steering against the push covers the distance asked for, less what the arm trails by.
    y0 = probe.y
    drive(core, probe, 2.0, OperatorCommand(steer_y=-1.0))
    drive(core, probe, 3.0)
    assert y0 - probe.y == pytest.approx(0.06 - 0.006 + core.cfg.steer_stop_lead_m, abs=0.003)


def test_without_the_give_the_probe_is_pushed_off_its_target():
    core = TeleopCore()
    probe = Probe(give_m_per_n=0.0015)
    core.start_episode(probe.position, PHANTOM)
    drive(core, probe, 20.0, known_give=0.0)
    out = drive(core, probe, 1.0, known_give=0.0)[-1]
    assert probe.y - out.steer_target[1] == pytest.approx(0.006, abs=0.0005)
    # A give that is known to 80 % leaves a fifth of that.
    drive(core, probe, 6.0, known_give=0.8)
    assert probe.y - out.steer_target[1] == pytest.approx(0.0012, abs=0.0003)


def test_the_compensated_give_is_limited_and_smoothed():
    core, probe = operating()
    home = probe.position
    first = core.step(position=home, force_n=4.0, dt=DT, command=IDLE, side_give=(0.0, 0.2))
    # One step moves the aim by a third of the way (0.02 s into a 0.04 s smoothing time).
    assert first.steer_target[1] - first.target_position[1] == pytest.approx(core.cfg.give_max_m / 3.0, rel=0.01)
    for _ in range(100):
        out = core.step(position=home, force_n=4.0, dt=DT, command=IDLE, side_give=(0.0, 0.2))
    assert out.steer_target[1] - out.target_position[1] == pytest.approx(core.cfg.give_max_m)
    assert out.target_position[0] == pytest.approx(out.steer_target[0])


def test_a_stuck_probe_does_not_wind_up_the_sideways_target():
    core, probe = operating()
    stuck = probe.position
    for _ in range(200):
        out = core.step(position=stuck, force_n=4.0, dt=DT, command=OperatorCommand(steer_x=1.0))
    assert out.steer_target[0] - stuck[0] == pytest.approx(core.cfg.steer_leash_m)
    # With nothing pushing the probe aside, the arm is aimed at the target itself.
    assert out.target_position[:2] == pytest.approx(out.steer_target)


def test_steering_stops_at_the_edge_of_the_scan_rectangle():
    core, probe = operating()
    drive(core, probe, 8.0, OperatorCommand(steer_y=1.0))
    assert probe.y == pytest.approx(PHANTOM.center[1] + core.cfg.scan_half_widths_m[1], abs=0.002)
    drive(core, probe, 6.0, OperatorCommand(steer_x=1.0))
    # Across the phantom the rectangle is narrow: further out the top falls away steeply.
    assert probe.x == pytest.approx(PHANTOM.center[0] + core.cfg.scan_half_widths_m[0], abs=0.002)
    # And back in again without delay.
    drive(core, probe, 1.0, OperatorCommand(steer_x=-1.0))
    assert probe.x < PHANTOM.center[0] + core.cfg.scan_half_widths_m[0] - 0.015


def test_the_scan_rectangle_never_reaches_the_edge_of_a_small_phantom():
    small = PhantomBox(center=(0.6, 0.0, 0.09), yaw_rad=0.0, half_extents=(0.06, 0.08, 0.101))
    core = TeleopCore()
    probe = Probe(surface=small.top_z - 0.005)
    core.start_episode(probe.position, small)
    drive(core, probe, 14.0)
    drive(core, probe, 6.0, OperatorCommand(steer_x=1.0, steer_y=1.0))
    assert probe.x == pytest.approx(0.6 + 0.06 - core.cfg.edge_margin_m, abs=0.002)
    assert probe.y == pytest.approx(0.08 - core.cfg.edge_margin_m, abs=0.002)


def test_a_probe_pushed_aside_is_pulled_back_not_followed():
    core, probe = operating()
    home = probe.position
    # The contact shoves the probe 20 mm sideways and 15 mm along, with no key held.
    pushed = (home[0] + 0.020, home[1] + 0.015, home[2])
    for _ in range(100):
        out = core.step(position=pushed, force_n=4.0, dt=DT, command=IDLE)
    assert out.steer_target == pytest.approx(home[:2], abs=1e-4)
    assert out.target_position[:2] == pytest.approx(home[:2], abs=1e-4)
    # Steering along y does not let go of x either, however long the probe is held back.
    for _ in range(200):
        out = core.step(position=pushed, force_n=4.0, dt=DT, command=OperatorCommand(steer_y=1.0))
    assert out.steer_target[0] == pytest.approx(home[0], abs=1e-4)
    assert out.steer_target[1] - pushed[1] == pytest.approx(core.cfg.steer_leash_m)
    # Nor does releasing the key: only the axis that was steered is brought back to the probe.
    out = core.step(position=pushed, force_n=4.0, dt=DT, command=IDLE)
    assert out.steer_target[0] == pytest.approx(home[0], abs=1e-4)
    assert out.steer_target[1] - pushed[1] == pytest.approx(core.cfg.steer_stop_lead_m)


def test_a_probe_stopped_outside_the_scan_rectangle_is_not_pulled_in_but_cannot_go_further_out():
    core = TeleopCore()
    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    drive(core, probe, 0.5)
    outside = probe.position
    out = core.step(position=outside, force_n=2.0, dt=DT, command=IDLE)
    assert core.stopped_by_contact
    assert out.target_position[:2] == pytest.approx(outside[:2])
    # Away from the phantom: refused. Towards it: allowed.
    for _ in range(50):
        out = core.step(position=outside, force_n=0.0, dt=DT, command=OperatorCommand(steer_x=-1.0))
    assert out.steer_target[0] == pytest.approx(outside[0])
    for _ in range(50):
        out = core.step(position=outside, force_n=0.0, dt=DT, command=OperatorCommand(steer_x=1.0))
    assert out.steer_target[0] == pytest.approx(outside[0] + core.cfg.steer_leash_m)


def test_sideways_motion_is_frozen_while_retracting():
    core, probe = operating()
    out = core.step(position=probe.position, force_n=20.0, dt=DT, command=OperatorCommand(steer_y=1.0))
    assert out.mode == "RETRACT" and out.tripped
    assert out.target_position[:2] == pytest.approx(probe.position[:2])
    assert out.target_position[2] >= probe.position[2]


def test_a_new_episode_keeps_the_dial_setting_and_clears_a_trip():
    core, probe = operating()
    core.step(position=probe.position, force_n=probe.force, dt=DT, command=OperatorCommand(dial_clicks=3))
    core.step(position=probe.position, force_n=20.0, dt=DT, command=IDLE)
    assert core.controller.tripped

    probe = Probe()
    core.start_episode(probe.position, PHANTOM)
    assert not core.operating
    drive(core, probe, 14.0)
    assert not core.controller.tripped
    assert core.controller.mode.value == "HOLD"
    assert probe.force == pytest.approx(5.5, abs=0.05)


def test_step_before_start_episode_is_an_error():
    with pytest.raises(RuntimeError):
        TeleopCore().step(position=START, force_n=0.0, dt=DT, command=IDLE)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_scripted_sessions_run_to_the_end_on_the_model(name):
    core = TeleopCore()
    probe = Probe()
    operator = ScriptedOperator(SCRIPTS[name])
    core.start_episode(probe.position, PHANTOM)
    for _ in range(script_steps(name)):
        command = operator.command(core.operate_time_s) if core.operating else IDLE
        out = core.step(position=probe.position, force_n=probe.force, dt=DT, command=command)
        probe.step(out.target_position)

    assert operator.finished
    assert out.mode == "HOLD" and not out.tripped
    final_n = 10.0 if name == "stress" else 4.0
    assert out.target_n == final_n
    assert probe.force == pytest.approx(final_n, abs=0.1)
    assert core.controller.trip_count == (1 if name == "selftest" else 0)
