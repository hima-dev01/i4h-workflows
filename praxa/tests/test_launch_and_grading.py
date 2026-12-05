"""CPU tests of the launcher's commands and of the selftest grader."""

from __future__ import annotations

import pytest

from praxa import launch
from praxa.run_log import summarize
from praxa.scripts import SCRIPTS, script_steps
from praxa.selftest_check import grade, grade_log, grade_stress, report
from praxa.tests.plant import simulate_session


def command(*argv: str) -> list[str]:
    args, extra = launch.parser().parse_known_args(list(argv))
    return launch.build(args, extra, launch.ROOT / "runs" / "test")


def value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_every_mode_runs_the_sensor_scene_under_the_policy_runner():
    for mode in launch.MODES:
        cmd = command(mode)
        assert cmd[1:3] == ["-m", "isaaclab_arena.evaluation.policy_runner"]
        assert value(cmd, "--external_environment_class_path") == "praxa.environments:PandaPhantomForce"
        # Environment options follow the scene name; runner and policy options precede it.
        scene = cmd.index("panda_phantom")
        assert cmd.index("--policy_type") < scene
        assert all(
            cmd.index(flag) > scene for flag in ("--free_scan", "--gel_friction", "--episode_steps") if flag in cmd
        )


def test_sweep_is_the_stock_task_with_the_force_readout():
    cmd = command("sweep")
    assert value(cmd, "--policy_type") == "praxa.policies.ForceSweepPolicy"
    assert value(cmd, "--num_episodes") == "1"
    for flag in (
        "--free_scan",
        "--fixed_phantom",
        "--gel_friction",
        "--tissue_stiffness",
        "--joint_armature",
        "--bmode",
        "--episode_steps",
    ):
        assert flag not in cmd


def test_teleop_defaults():
    cmd = command("teleop")
    assert value(cmd, "--policy_type") == "praxa.policies.ForceTeleopPolicy"
    assert value(cmd, "--operator") == "keyboard"
    assert value(cmd, "--target_n") == "4.0"
    assert value(cmd, "--viz") == "kit"
    assert value(cmd, "--gel_friction") == str(launch.GEL_FRICTION)
    assert value(cmd, "--tissue_stiffness") == str(launch.TISSUE_STIFFNESS)
    assert value(cmd, "--tissue_damping") == "8"
    assert value(cmd, "--joint_armature") == str(launch.JOINT_ARMATURE)
    assert value(cmd, "--episode_steps") == str(launch.TELEOP_EPISODE_STEPS)
    assert "--free_scan" in cmd and "--fixed_phantom" in cmd
    assert "--enable_cameras" not in cmd and "--manual_start" not in cmd


def test_teleop_options():
    cmd = command(
        "teleop",
        "--target",
        "6",
        "--manual-start",
        "--no-gel",
        "--random-phantom",
        "--cameras",
        "--episode-steps",
        "1500",
    )
    assert value(cmd, "--target_n") == "6.0"
    assert "--manual_start" in cmd and "--enable_cameras" in cmd
    assert "--gel_friction" not in cmd and "--fixed_phantom" not in cmd
    assert value(cmd, "--episode_steps") == "1500"
    assert value(command("teleop", "--gel", "0.05"), "--gel_friction") == "0.05"
    assert "--tissue_stiffness" not in command("teleop", "--rigid")
    assert "--joint_armature" not in command("teleop", "--no-armature")
    assert "--bmode" in command("teleop") and "--bmode" in command("selftest")
    assert "--bmode" not in command("teleop", "--no-bmode")
    softer = command("teleop", "--tissue", "100")
    assert (value(softer, "--tissue_stiffness"), value(softer, "--tissue_damping")) == ("100.0", "4")
    assert value(command("selftest", "--via-keys"), "--operator") == "selftest"
    assert "--inject_keys" in command("selftest", "--via-keys")
    assert "--inject_keys" not in command("teleop", "--via-keys")


@pytest.mark.parametrize("mode", sorted(SCRIPTS))
def test_scripted_modes_run_for_the_length_of_their_script(mode):
    cmd = command(mode, "--headless")
    assert value(cmd, "--operator") == mode
    assert value(cmd, "--num_steps") == str(script_steps(mode))
    assert int(value(cmd, "--episode_steps")) > script_steps(mode)
    assert "--num_episodes" not in cmd and "--viz" not in cmd


def test_unknown_options_pass_through_to_the_policy_runner():
    cmd = command("demo", "--seed", "7")
    assert value(cmd, "--seed") == "7"
    assert cmd.index("--seed") < cmd.index("panda_phantom")


def test_the_selftest_passes_on_the_model():
    checks = grade(simulate_session("selftest"))
    assert all(check.passed for check in checks), report(checks)
    assert len(checks) == 18


def test_a_log_that_stops_short_fails():
    rows = simulate_session("selftest")
    checks = grade(rows[: len(rows) // 2])
    assert [check.name for check in checks] == ["log is complete"]
    assert not checks[0].passed


def test_a_cap_that_does_not_trip_fails():
    rows = simulate_session("selftest")
    for row in rows:
        if row["segment"] in ("manual_press", "locked"):
            row["mode"] = "MANUAL"
            row["tripped"] = 0.0
    failed = {check.name for check in grade(rows) if not check.passed}
    assert "hard cap trips and the probe retracts" in failed


def test_a_force_that_misses_the_dial_fails():
    rows = simulate_session("selftest")
    for row in rows:
        if row["segment"] == "dial_up":
            row["force_n"] = 4.0
    failed = {check.name for check in grade(rows) if not check.passed}
    assert failed == {"dial: dial_up reaches 6 N"}


def test_a_trip_in_normal_use_fails():
    rows = simulate_session("selftest")
    steering = [row for row in rows if row["segment"] == "steer_right"]
    steering[10]["force_n"] = 17.0
    failed = {check.name for check in grade(rows) if not check.passed}
    assert "no trip in normal use" in failed


def test_the_stress_run_passes_on_the_model():
    rows = simulate_session("stress")
    checks = grade_stress(rows)
    assert all(check.passed for check in checks), report(checks)
    assert len(checks) == 9
    # The log names its own script, so the right grader is picked from it.
    assert [check.name for check in grade_log(rows)] == [check.name for check in checks]
    assert len(grade_log(simulate_session("selftest"))) == 18


def test_a_probe_that_slides_off_course_fails_the_stress_run():
    rows = simulate_session("stress")
    for index, row in enumerate(row for row in rows if row["segment"] == "at10_right"):
        row["probe_x_m"] += 0.0002 * index
    failed = {check.name for check in grade_stress(rows) if not check.passed}
    assert failed == {"probe does not slide off course"}


def test_a_trip_fails_the_stress_run():
    rows = simulate_session("stress")
    [row for row in rows if row["segment"] == "at8_toward"][5]["force_n"] = 15.5
    failed = {check.name for check in grade_stress(rows) if not check.passed}
    assert failed == {"no hard-cap trip"}


def test_summary_line():
    line = summarize(simulate_session("selftest"))
    assert "hard-cap trips 1" in line
    assert "3350 steps, 67.0 s simulated" in line
    assert summarize([]) == "no steps logged"
