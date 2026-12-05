"""CPU tests of the operator's key handling and of scripted operators."""

from __future__ import annotations

import pytest

from praxa.operator_input import (
    KeyTracker,
    OperatorCommand,
    ScriptedOperator,
    ScriptSegment,
    keys_for,
    scale_steer,
)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_a_held_key_steers_until_it_is_released(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("W", "press")
    assert tracker.command().steer_x == 1.0
    clock.now += 0.3
    tracker.on_event("W", "repeat")
    clock.now += 0.3
    assert tracker.command().steer_x == 1.0
    tracker.on_event("W", "release")
    assert tracker.command() == OperatorCommand()


def test_directions_match_the_stock_keyboard_teleoperation(clock):
    expected = {"W": (1.0, 0.0, 0.0), "S": (-1.0, 0.0, 0.0), "A": (0.0, 1.0, 0.0), "D": (0.0, -1.0, 0.0)}
    expected |= {"Q": (0.0, 0.0, 1.0), "E": (0.0, 0.0, -1.0)}
    for key, (x, y, height) in expected.items():
        tracker = KeyTracker(clock=clock)
        tracker.on_event(key, "press")
        command = tracker.command()
        assert (command.steer_x, command.steer_y, command.height) == (x, y, height), key


def test_opposite_keys_cancel(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("A", "press")
    tracker.on_event("D", "press")
    assert tracker.command().steer_y == 0.0


def test_a_lost_release_stops_the_probe_after_the_timeout(clock):
    tracker = KeyTracker(hold_ttl_s=0.7, clock=clock)
    tracker.on_event("D", "press")
    clock.now += 0.6
    assert tracker.command().steer_y == -1.0
    clock.now += 0.2
    assert tracker.command().steer_y == 0.0


def test_the_keyboard_state_overrules_key_events(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("W", "press")
    # The release event never arrived, but the keyboard says the key is up.
    assert tracker.command(lambda key: False).steer_x == 0.0
    # And a key that is down steers even if its press event was missed.
    assert tracker.command(lambda key: key == "S").steer_x == -1.0


def test_dial_keys_count_once_per_press(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("EQUAL", "press")
    tracker.on_event("EQUAL", "repeat")
    tracker.on_event("EQUAL", "press")  # auto-repeat delivered as presses
    assert tracker.command().dial_clicks == 1
    assert tracker.command().dial_clicks == 0
    tracker.on_event("EQUAL", "release")
    tracker.on_event("EQUAL", "press")
    tracker.on_event("EQUAL", "release")
    tracker.on_event("MINUS", "press")
    tracker.on_event("MINUS", "release")
    tracker.on_event("MINUS", "press")
    assert tracker.command().dial_clicks == -1


@pytest.mark.parametrize(("key", "clicks"), [("EQUAL", 1), ("NUMPAD_ADD", 1), ("UP", 1), ("MINUS", -1), ("DOWN", -1)])
def test_dial_key_aliases(clock, key, clicks):
    tracker = KeyTracker(clock=clock)
    tracker.on_event(key, "press")
    assert tracker.command().dial_clicks == clicks


def test_toggle_fires_once_per_press_and_two_presses_cancel(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("P", "press")
    tracker.on_event("P", "repeat")
    assert tracker.command().toggle_auto is True
    assert tracker.command().toggle_auto is False
    tracker.on_event("P", "release")
    tracker.on_event("P", "press")
    tracker.on_event("P", "release")
    tracker.on_event("P", "press")
    assert tracker.command().toggle_auto is False


def test_clear_forgets_held_keys_and_pending_presses(clock):
    tracker = KeyTracker(clock=clock)
    tracker.on_event("W", "press")
    tracker.on_event("EQUAL", "press")
    tracker.clear()
    assert tracker.command() == OperatorCommand()


def test_unrelated_keys_do_nothing(clock):
    tracker = KeyTracker(clock=clock)
    for key in ("SPACE", "F", "ESCAPE", "K", "1"):
        tracker.on_event(key, "press")
    assert tracker.command() == OperatorCommand()


def test_diagonal_steering_is_no_faster():
    command = scale_steer(OperatorCommand(steer_x=1.0, steer_y=-1.0))
    assert (command.steer_x**2 + command.steer_y**2) ** 0.5 == pytest.approx(1.0)
    assert command.steer_x == pytest.approx(-command.steer_y)
    assert scale_steer(OperatorCommand(steer_x=1.0)) == OperatorCommand(steer_x=1.0)


SCRIPT = (
    ScriptSegment("wait", 1.0),
    ScriptSegment("left", 2.0, steer_y=1.0),
    ScriptSegment("dial", 1.0, dial_clicks=2),
    ScriptSegment("off", 1.0, toggle_auto=True),
)


def test_script_plays_segments_against_time():
    operator = ScriptedOperator(SCRIPT)
    assert operator.duration_s == 5.0
    assert operator.command(0.0).segment == "wait"
    assert operator.command(0.98).segment == "wait"
    left = operator.command(1.0)
    assert (left.segment, left.steer_y) == ("left", 1.0)
    assert operator.command(2.5).steer_y == 1.0
    assert not operator.finished
    assert operator.command(5.0).segment == "done"
    assert operator.finished


def test_script_presses_are_delivered_exactly_once():
    operator = ScriptedOperator(SCRIPT)
    clicks = toggles = 0
    for step in range(300):
        command = operator.command(step * 0.02)
        clicks += command.dial_clicks
        toggles += int(command.toggle_auto)
    assert (clicks, toggles) == (2, 1)


def test_a_segment_shorter_than_a_step_still_delivers_its_presses():
    operator = ScriptedOperator(
        (ScriptSegment("a", 0.5), ScriptSegment("tap", 0.001, dial_clicks=3), ScriptSegment("b", 0.5))
    )
    assert operator.command(0.49).dial_clicks == 0
    command = operator.command(0.51)
    assert (command.segment, command.dial_clicks) == ("b", 3)


def test_script_restarts():
    operator = ScriptedOperator(SCRIPT)
    operator.command(10.0)
    operator.restart()
    assert not operator.finished
    assert operator.command(0.0).segment == "wait"


def test_an_empty_script_is_rejected():
    with pytest.raises(ValueError):
        ScriptedOperator(())


def test_keys_for_a_command_round_trip_through_the_tracker(clock):
    commands = [
        OperatorCommand(),
        OperatorCommand(steer_x=1.0),
        OperatorCommand(steer_y=-1.0, height=1.0),
        OperatorCommand(steer_x=-1.0, steer_y=1.0, height=-1.0),
    ]
    assert keys_for(commands[0]) == set()
    assert keys_for(commands[3]) == {"S", "A", "E"}
    for command in commands:
        tracker = KeyTracker(clock=clock)
        for key in keys_for(command):
            tracker.on_event(key, "press")
        assert tracker.command() == command
