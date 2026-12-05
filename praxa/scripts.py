"""Scripted operators: fixed key sequences that stand in for a person at the keyboard.

``SELFTEST`` exercises every feature, the hard cap included, with the same commands the
keys give; ``praxa/run.sh selftest`` runs it and grades the log. ``DEMO`` is the same scan
without the over-pressing, for showing the display without anyone driving.
"""

from __future__ import annotations

from praxa.operator_input import ScriptSegment

_SCAN = (
    # Auto-pressure is on from the start: the probe finds the surface and settles on the target.
    ScriptSegment("touchdown", 8.0),
    ScriptSegment("hold", 3.0),
    ScriptSegment("steer_left", 2.0, steer_y=1.0),
    ScriptSegment("steer_right", 4.0, steer_y=-1.0),
    ScriptSegment("steer_left_back", 2.0, steer_y=1.0),
    ScriptSegment("steer_away", 1.5, steer_x=1.0),
    ScriptSegment("steer_toward", 3.0, steer_x=-1.0),
    ScriptSegment("steer_away_back", 1.5, steer_x=1.0),
    ScriptSegment("settle", 1.5),
    ScriptSegment("dial_up", 3.0, dial_clicks=4),  # 4.0 -> 6.0 N
    ScriptSegment("dial_down", 3.0, dial_clicks=-8),  # 6.0 -> 2.0 N
)

SELFTEST = (
    *_SCAN,
    ScriptSegment("dial_max", 4.0, dial_clicks=30),  # stops at the top of the dial, 10.0 N
    ScriptSegment("dial_back", 3.0, dial_clicks=-12),  # 10.0 -> 4.0 N
    ScriptSegment("auto_off", 1.5, toggle_auto=True),
    ScriptSegment("manual_lift", 2.0, height=1.0),
    # Leaning on the lower key: the probe lands, presses harder and harder, and trips the cap.
    ScriptSegment("manual_press", 4.5, height=-1.0),
    # Still leaning on it after the retract: lowering stays locked until auto-pressure is re-engaged.
    ScriptSegment("locked", 1.5, height=-1.0),
    ScriptSegment("reengage", 10.0, toggle_auto=True),
    ScriptSegment("final_hold", 2.0),
)

DEMO = (
    *_SCAN,
    ScriptSegment("dial_back", 3.0, dial_clicks=4),  # 2.0 -> 4.0 N
    ScriptSegment("final_hold", 3.0),
)

_SWEEPS = (
    ("left", 2.0, 0.0, 1.0),
    ("right", 4.0, 0.0, -1.0),
    ("left_back", 2.0, 0.0, 1.0),
    ("away", 1.5, 1.0, 0.0),
    ("toward", 3.0, -1.0, 0.0),
    ("away_back", 1.5, 1.0, 0.0),
)


def _sweeps(prefix: str) -> tuple[ScriptSegment, ...]:
    return tuple(ScriptSegment(f"{prefix}_{name}", duration, steer_x=x, steer_y=y) for name, duration, x, y in _SWEEPS)


#: The same sweeps at the firmest dial settings, to see how much room is left under the hard cap.
STRESS = (
    ScriptSegment("touchdown", 8.0),
    ScriptSegment("dial_8", 3.0, dial_clicks=8),  # 4.0 -> 8.0 N
    *_sweeps("at8"),
    ScriptSegment("dial_10", 3.0, dial_clicks=4),  # 8.0 -> 10.0 N
    *_sweeps("at10"),
    ScriptSegment("settle", 2.0),
)

SCRIPTS = {"selftest": SELFTEST, "demo": DEMO, "stress": STRESS}

#: Simulated seconds allowed for the move from the start pose to the hover point before a script starts.
APPROACH_ALLOWANCE_S = 6.0


def script_duration_s(name: str) -> float:
    """Simulated seconds a script runs for, once the probe is over the phantom."""
    return sum(segment.duration_s for segment in SCRIPTS[name])


def script_steps(name: str, step_dt: float = 0.02) -> int:
    """Control steps a scripted run needs, the approach included."""
    return int(round((APPROACH_ALLOWANCE_S + script_duration_s(name)) / step_dt))
