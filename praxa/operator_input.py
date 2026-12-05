"""What the operator asks for each control step: from the keyboard, or from a script.

Key bindings keep the stock keyboard teleoperation's directions (``W``/``S`` along the robot's
x axis, ``A``/``D`` along y, ``Q``/``E`` up and down) and add the pressure controls.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

#: Held keys that steer the probe sideways, as (x, y) directions in the robot base frame.
STEER_KEYS = {"W": (1.0, 0.0), "S": (-1.0, 0.0), "A": (0.0, 1.0), "D": (0.0, -1.0)}
#: Held keys that raise and lower the probe while auto-pressure is off.
HEIGHT_KEYS = {"Q": 1.0, "E": -1.0}
#: Keys that turn the pressure dial one step per press.
DIAL_KEYS = {"EQUAL": 1, "NUMPAD_ADD": 1, "UP": 1, "MINUS": -1, "NUMPAD_SUBTRACT": -1, "DOWN": -1}
#: Key that switches auto-pressure on and off.
TOGGLE_KEY = "P"

KEY_HELP = (
    "W/S and A/D steer the probe sideways | = and - raise and lower the target force by 0.5 N "
    "(up/down arrows too) | P auto-pressure on/off | Q/E raise/lower by hand while it is off"
)


@dataclass(frozen=True)
class OperatorCommand:
    """One control step's request."""

    steer_x: float = 0.0
    """Sideways along the robot base x axis, -1 to 1."""
    steer_y: float = 0.0
    """Sideways along the robot base y axis, -1 to 1."""
    height: float = 0.0
    """Raise (+) or lower (-) by hand; multiples of the manual speed. Used only while auto-pressure is off."""
    dial_clicks: int = 0
    """Pressure dial steps since the previous command; negative lowers the target."""
    toggle_auto: bool = False
    """Whether auto-pressure was switched since the previous command."""
    segment: str = ""
    """Name of the script segment that produced the command; empty for a person."""


class KeyTracker:
    """Turns key events and key states into :class:`OperatorCommand`. No simulator imports.

    Held keys are read from the keyboard's current state where that is available, because a
    dropped key-release event would otherwise leave the probe moving. Where it is not, a key
    counts as held from its press until its release, or until its repeat events stop arriving.
    Dial and toggle keys act once per physical press: auto-repeat while a key is held is ignored.
    """

    def __init__(self, hold_ttl_s: float = 0.7, clock: Callable[[], float] = time.monotonic) -> None:
        self._hold_ttl_s = hold_ttl_s
        self._clock = clock
        self._last_seen: dict[str, float] = {}
        self._dial_clicks = 0
        self._toggles = 0

    def on_event(self, key: str, kind: str) -> None:
        """Record a key event.

        Args:
            key: Key name as Kit reports it, such as ``"W"``, ``"EQUAL"`` or ``"UP"``.
            kind: ``"press"``, ``"repeat"`` or ``"release"``.
        """
        now = self._clock()
        if kind == "release":
            self._last_seen.pop(key, None)
            return
        if kind not in ("press", "repeat"):
            return
        last = self._last_seen.get(key)
        fresh_press = kind == "press" and (last is None or now - last > self._hold_ttl_s)
        self._last_seen[key] = now
        if not fresh_press:
            return
        if key in DIAL_KEYS:
            self._dial_clicks += DIAL_KEYS[key]
        elif key == TOGGLE_KEY:
            self._toggles += 1

    def command(self, is_down: Callable[[str], bool | None] | None = None) -> OperatorCommand:
        """The request since the previous call.

        Args:
            is_down: Returns whether a key is physically down, or ``None`` if that cannot be read.
        """

        def held(key: str) -> bool:
            state = is_down(key) if is_down is not None else None
            if state is not None:
                if not state:
                    self._last_seen.pop(key, None)
                return state
            last = self._last_seen.get(key)
            return last is not None and self._clock() - last <= self._hold_ttl_s

        steer_x = sum(direction[0] for key, direction in STEER_KEYS.items() if held(key))
        steer_y = sum(direction[1] for key, direction in STEER_KEYS.items() if held(key))
        height = sum(direction for key, direction in HEIGHT_KEYS.items() if held(key))
        command = OperatorCommand(
            steer_x=steer_x,
            steer_y=steer_y,
            height=height,
            dial_clicks=self._dial_clicks,
            toggle_auto=self._toggles % 2 == 1,
        )
        self._dial_clicks = 0
        self._toggles = 0
        return command

    def clear(self) -> None:
        """Forget every held key and pending press."""
        self._last_seen.clear()
        self._dial_clicks = 0
        self._toggles = 0


class KeyboardOperator:
    """Reads the operator's keys from the Kit application window."""

    help_text = KEY_HELP

    def __init__(self) -> None:
        import carb  # noqa: PLC0415 - needs a running Kit
        import omni.appwindow  # noqa: PLC0415

        self._carb_input = carb.input
        self._input = carb.input.acquire_input_interface()
        window = omni.appwindow.get_default_app_window()
        if window is None:
            raise RuntimeError("keyboard teleoperation needs a Kit window; run without --headless")
        self._keyboard = window.get_keyboard()
        self._tracker = KeyTracker()
        self._poll = True
        names = (*STEER_KEYS, *HEIGHT_KEYS)
        self._buttons = {name: getattr(carb.input.KeyboardInput, name) for name in names}
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_event)

    def command(self, _time_s: float = 0.0) -> OperatorCommand:
        return self._tracker.command(self._is_down)

    @property
    def finished(self) -> bool:
        return False

    def restart(self) -> None:
        self._tracker.clear()

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
            self._subscription = None

    def _is_down(self, key: str) -> bool | None:
        if not self._poll:
            return None
        try:
            return bool(self._input.get_keyboard_value(self._keyboard, self._buttons[key]))
        except Exception:  # noqa: BLE001 - fall back to key events for the rest of the session
            self._poll = False
            return None

    def _on_event(self, event, *_args) -> bool:
        # Across carb versions the input is an enum or its name, and digits arrive as KEY_1.
        key = str(getattr(event.input, "name", event.input)).rsplit(".", maxsplit=1)[-1].removeprefix("KEY_").upper()
        types = self._carb_input.KeyboardEventType
        if event.type == types.KEY_PRESS:
            self._tracker.on_event(key, "press")
        elif event.type == types.KEY_REPEAT:
            self._tracker.on_event(key, "repeat")
        elif event.type == types.KEY_RELEASE:
            self._tracker.on_event(key, "release")
        return True


def keys_for(command: OperatorCommand) -> set[str]:
    """The keys a person would hold down to give ``command``'s steering and height."""
    keys = set()
    for key, (x, y) in STEER_KEYS.items():
        if x * command.steer_x > 0.0 or y * command.steer_y > 0.0:
            keys.add(key)
    for key, direction in HEIGHT_KEYS.items():
        if direction * command.height > 0.0:
            keys.add(key)
    return keys


class KeyInjector:
    """Presses keys in the Kit window as a script directs, to test the keyboard path without a person."""

    def __init__(self) -> None:
        import carb  # noqa: PLC0415 - needs a running Kit
        import omni.appwindow  # noqa: PLC0415

        self._provider = carb.input.acquire_input_provider()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._events = carb.input.KeyboardEventType
        self._inputs = carb.input.KeyboardInput
        self._down: set[str] = set()

    def apply(self, command: OperatorCommand) -> None:
        """Bring the held keys in line with ``command`` and tap its one-off keys."""
        wanted = keys_for(command)
        for key in sorted(self._down - wanted):
            self._send(key, self._events.KEY_RELEASE)
        for key in sorted(wanted - self._down):
            self._send(key, self._events.KEY_PRESS)
        self._down = wanted
        for _ in range(abs(command.dial_clicks)):
            self._tap("EQUAL" if command.dial_clicks > 0 else "MINUS")
        if command.toggle_auto:
            self._tap(TOGGLE_KEY)

    def release_all(self) -> None:
        self.apply(OperatorCommand())

    def _tap(self, key: str) -> None:
        self._send(key, self._events.KEY_PRESS)
        self._send(key, self._events.KEY_RELEASE)

    def _send(self, key: str, event) -> None:
        self._provider.buffer_keyboard_key_event(self._keyboard, event, getattr(self._inputs, key), 0)


@dataclass(frozen=True)
class ScriptSegment:
    """A stretch of scripted operation: one-off presses at its start, then held keys for its duration."""

    name: str
    duration_s: float
    steer_x: float = 0.0
    steer_y: float = 0.0
    height: float = 0.0
    dial_clicks: int = 0
    toggle_auto: bool = False


class ScriptedOperator:
    """Plays a fixed sequence of :class:`ScriptSegment` against simulation time."""

    def __init__(self, segments: Sequence[ScriptSegment]) -> None:
        if not segments:
            raise ValueError("a script needs at least one segment")
        self._segments = tuple(segments)
        self._index = -1
        self._ends = []
        end = 0.0
        for segment in self._segments:
            end += segment.duration_s
            self._ends.append(end)

    @property
    def duration_s(self) -> float:
        return self._ends[-1]

    @property
    def finished(self) -> bool:
        return self._index >= len(self._segments)

    def restart(self) -> None:
        self._index = -1

    def close(self) -> None:
        pass

    def command(self, time_s: float) -> OperatorCommand:
        """The request at ``time_s`` seconds after the operator took over.

        One-off presses of every segment entered since the previous call are added up, so a
        short segment is never skipped.
        """
        dial_clicks = 0
        toggles = 0
        while self._index < len(self._segments) and (self._index < 0 or time_s >= self._ends[self._index]):
            self._index += 1
            if self._index < len(self._segments):
                dial_clicks += self._segments[self._index].dial_clicks
                toggles += int(self._segments[self._index].toggle_auto)
        if self.finished:
            return OperatorCommand(dial_clicks=dial_clicks, toggle_auto=toggles % 2 == 1, segment="done")
        segment = self._segments[self._index]
        return OperatorCommand(
            steer_x=segment.steer_x,
            steer_y=segment.steer_y,
            height=segment.height,
            dial_clicks=dial_clicks,
            toggle_auto=toggles % 2 == 1,
            segment=segment.name,
        )


def scale_steer(command: OperatorCommand, limit: float = 1.0) -> OperatorCommand:
    """The command with its sideways direction limited to ``limit`` in length, so diagonals are no faster."""
    length = (command.steer_x**2 + command.steer_y**2) ** 0.5
    if length <= limit or length == 0.0:
        return command
    return replace(command, steer_x=command.steer_x * limit / length, steer_y=command.steer_y * limit / length)
