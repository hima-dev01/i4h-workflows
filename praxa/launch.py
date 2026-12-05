"""Builds and runs the Arena policy-runner commands of the praxa force demo.

``praxa/run.sh`` calls this; ``praxa/run.sh --help`` lists the modes and options. Each run
writes to ``runs/praxa_<mode>/<YYYYMMDD_HHMMSS>/`` and is recorded under ``.run/pids.d/`` the
way ``./run.sh`` records its own, so ``./stop.sh praxa_<mode>`` stops it.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from praxa.run_log import load_rows, summarize  # noqa: E402
from praxa.scripts import SCRIPTS, script_steps  # noqa: E402
from praxa.selftest_check import GRADERS, grade_log, report  # noqa: E402

ARENA_PYTHON = ROOT / "arena" / ".venv" / "bin" / "python"
PID_DIR = Path(os.environ.get("I4H_PID_DIR", ROOT / ".run" / "pids.d"))
ENVIRONMENT = "praxa.environments:PandaPhantomForce"
SCENE = "panda_phantom"
#: Friction coefficient that stands in for ultrasound gel.
GEL_FRICTION = 0.1
#: Contact spring and damper per contact point that stand in for soft tissue [N/m, N s/m].
TISSUE_STIFFNESS = 200.0
TISSUE_DAMPING = 8.0
#: Rotor inertia given to every arm joint [kg m^2]; the stock joints have none (see environments.py).
JOINT_ARMATURE = 0.1
#: Control steps of a keyboard session unless --episode-steps says otherwise: 5 simulated minutes.
TELEOP_EPISODE_STEPS = 15000

#: Trace files the livestream writes into the working directory.
STREAM_TRACES = "NvStreamer-*.etli"

MODES = {
    "sweep": "the stock scripted sweep, with the force printed, displayed and logged",
    "teleop": "you steer with the keyboard; the controller holds the target force",
    "demo": "a scripted scan with nobody driving, for looking at the display",
    "selftest": "a scripted scan that also trips the hard cap, then grades the log",
    "stress": "scripted sweeps at 8 N and 10 N, graded: the room left under the hard cap",
}

EPILOG = """\
other commands:
  praxa/run.sh show <mode> [options]    print the command instead of running it
  praxa/run.sh check <force_log.csv>    grade the log of a selftest or stress run
  praxa/run.sh test                     run the CPU tests

viewer: prefix a run with LIVESTREAM=2 and open https://<this-instance-host>/viewer/
stop a run: Ctrl+C, or from another shell ./stop.sh praxa_<mode>
"""


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="praxa/run.sh",
        description="Force-aware ultrasound teleoperation demo on the PandaPhantom scene.\n\nmodes:\n"
        + "\n".join(f"  {name:<9} {text}" for name, text in MODES.items()),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument("mode", choices=tuple(MODES))
    cli.add_argument("--headless", action="store_true", help="no viewer (keyboard teleoperation needs one)")
    cli.add_argument("--target", type=float, default=4.0, metavar="N", help="target force at the start [N] (default 4)")
    cli.add_argument("--manual-start", action="store_true", help="start with auto-pressure off")
    cli.add_argument(
        "--via-keys",
        action="store_true",
        help="scripted modes: play the script by pressing the keys in the viewer, to test the keyboard path",
    )
    cli.add_argument("--episodes", type=int, default=1, help="episodes to run in sweep and teleop (default 1)")
    cli.add_argument(
        "--episode-steps",
        type=int,
        default=None,
        metavar="N",
        help=f"length of a teleop episode in control steps of 0.02 s (default {TELEOP_EPISODE_STEPS})",
    )
    cli.add_argument(
        "--gel",
        type=float,
        default=None,
        metavar="MU",
        help=f"probe-phantom friction coefficient (default {GEL_FRICTION} in every mode but sweep)",
    )
    cli.add_argument("--no-gel", action="store_true", help="keep the stock scene's dry contact (friction 0.5)")
    cli.add_argument(
        "--tissue",
        type=float,
        default=None,
        metavar="K",
        help=f"contact spring stiffness per contact point [N/m] (default {TISSUE_STIFFNESS:g} in every mode but sweep)",
    )
    cli.add_argument("--rigid", action="store_true", help="keep the stock scene's rigid contact")
    cli.add_argument(
        "--no-armature",
        action="store_true",
        help=f"keep the stock arm joints, without the {JOINT_ARMATURE:g} kg m^2 of rotor inertia "
        "every mode but sweep adds",
    )
    cli.add_argument(
        "--random-phantom",
        action="store_true",
        help="move and turn the phantom at every reset, as the stock task does (always on in sweep)",
    )
    cli.add_argument(
        "--no-bmode",
        action="store_true",
        help="no simulated ultrasound image (it is shown in every mode but sweep once "
        "praxa/setup_ultrasound.sh has run)",
    )
    cli.add_argument("--cameras", action="store_true", help="render the scene's cameras too (halves the step rate)")
    cli.add_argument(
        "--stock-view", action="store_true", help="keep the stock viewer camera, which looks at the robot base"
    )
    cli.add_argument(
        "--print-every", type=int, default=1, metavar="N", help="print the force every N steps (default 1)"
    )
    cli.add_argument(
        "--screenshots", type=float, default=0.0, metavar="S", help="save a viewer picture every S simulated seconds"
    )
    cli.add_argument("--run-dir", type=Path, default=None, help="directory for this run's files")
    return cli


def build(args: argparse.Namespace, extra: list[str], run_dir: Path) -> list[str]:
    """The policy-runner command for ``args``."""
    scripted = args.mode in SCRIPTS
    command = [str(ARENA_PYTHON), "-m", "isaaclab_arena.evaluation.policy_runner"]
    if args.mode == "sweep":
        command += ["--policy_type", "praxa.policies.ForceSweepPolicy", "--num_episodes", str(args.episodes)]
    else:
        command += ["--policy_type", "praxa.policies.ForceTeleopPolicy"]
        command += ["--operator", args.mode if scripted else "keyboard", "--target_n", str(args.target)]
        if args.manual_start:
            command.append("--manual_start")
        if args.via_keys and scripted:
            command.append("--inject_keys")
        if args.screenshots > 0:
            command += ["--screenshot_every_s", str(args.screenshots)]
        if not args.no_bmode:
            command.append("--bmode")
        # A script runs for its own length; a person for the episodes asked for.
        command += ["--num_steps", str(script_steps(args.mode))] if scripted else ["--num_episodes", str(args.episodes)]
    command += ["--print_every", str(args.print_every)]
    if not args.headless:
        command += ["--viz", "kit"]
    if args.cameras:
        command.append("--enable_cameras")
    command += ["--output_base_dir", str(run_dir / "outputs")]
    command += extra
    command += ["--external_environment_class_path", ENVIRONMENT, SCENE]

    # The sweep is the stock task, so it keeps the stock contact unless asked otherwise.
    stock = args.mode == "sweep"
    gel = None if args.no_gel else args.gel if args.gel is not None else None if stock else GEL_FRICTION
    tissue = None if args.rigid else args.tissue if args.tissue is not None else None if stock else TISSUE_STIFFNESS
    if gel is not None:
        command += ["--gel_friction", str(gel)]
    if tissue is not None:
        # The damper keeps the ratio of the defaults.
        damping = tissue * TISSUE_DAMPING / TISSUE_STIFFNESS
        command += ["--tissue_stiffness", str(tissue), "--tissue_damping", f"{damping:g}"]
    if args.mode != "sweep":
        if not args.no_armature:
            command += ["--joint_armature", str(JOINT_ARMATURE)]
        # A scan session ends at its step budget, not when the stock sweep's criteria happen to be met.
        command.append("--free_scan")
        if not args.stock_view:
            command.append("--scan_view")
        if not args.random_phantom:
            command.append("--fixed_phantom")
        steps = script_steps(args.mode) + 500 if scripted else args.episode_steps or TELEOP_EPISODE_STEPS
        command += ["--episode_steps", str(steps)]
    elif args.episode_steps:
        command += ["--episode_steps", str(args.episode_steps)]
    return command


def child_env(run_dir: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["I4H_RUN_DIR"] = str(run_dir)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH", "")]))
    return env


def show(command: list[str], run_dir: Path) -> None:
    variables = f"OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH={shlex.quote(str(ROOT))} I4H_RUN_DIR={shlex.quote(str(run_dir))}"
    print(f"{variables} {shlex.join(command)}")


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(process: subprocess.Popen) -> None:
    """Stop the simulator's process group: Ctrl+C first, then harder."""
    for sig, wait_s in ((signal.SIGINT, 10.0), (signal.SIGTERM, 20.0), (signal.SIGKILL, 5.0)):
        if process.poll() is not None and not _group_alive(process.pid):
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if process.poll() is not None and not _group_alive(process.pid):
                return
            time.sleep(0.25)


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def run(args: argparse.Namespace, extra: list[str]) -> int:
    if not ARENA_PYTHON.is_file():
        print(f"!! missing Arena environment {ARENA_PYTHON}; run ./setup.sh (see praxa/NOTES.md)", file=sys.stderr)
        return 2
    needs_keys = args.mode == "teleop" or args.via_keys
    if needs_keys and args.headless and not os.environ.get("LIVESTREAM", "0").strip("0"):
        print("!! the keyboard needs the viewer: drop --headless, or run with LIVESTREAM=2", file=sys.stderr)
        return 2
    name = f"praxa_{args.mode}"
    run_dir = (args.run_dir or ROOT / "runs" / name / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    command = build(args, extra, run_dir)
    if args.show:
        show(command, run_dir)
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"==> run dir {run_dir}", flush=True)
    print(f"==> {name}: {shlex.join(command)}", flush=True)
    if os.environ.get("LIVESTREAM", "0").strip("0"):
        print("==> viewer: https://<this-instance-host>/viewer/ (the scene appears after about a minute)", flush=True)
    # stop.sh and a plain kill end the run the way Ctrl+C does.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = PID_DIR / f"{name}.{os.getpid()}"
    traces_before = set(ROOT.glob(STREAM_TRACES))
    process = None
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=child_env(run_dir), start_new_session=True)
        pid_file.write_text(f"{process.pid}\n")
        returncode = process.wait()
    except KeyboardInterrupt:
        print("!! interrupted; stopping the simulator", file=sys.stderr, flush=True)
        returncode = 130
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if process is not None:
            stop_group(process)
        pid_file.unlink(missing_ok=True)
        # The livestream leaves a trace file in the working directory: keep it with its run.
        for trace in set(ROOT.glob(STREAM_TRACES)) - traces_before:
            trace.rename(run_dir / trace.name)

    log = run_dir / "force_log.csv"
    if not log.is_file():
        print(f"!! {name}: no log was written ({log})", file=sys.stderr)
        return returncode or 1
    rows = load_rows(log)
    print(f"==> {name}: {summarize(rows)}", flush=True)
    print(f"==> log {log}", flush=True)
    if args.mode in GRADERS:
        checks = GRADERS[args.mode](rows)
        print(report(checks), flush=True)
        if not all(check.passed for check in checks):
            return returncode or 1
    return 128 - returncode if returncode < 0 else returncode


def main(argv: list[str]) -> int:
    if argv and argv[0] == "check":
        if len(argv) != 2:
            print("usage: praxa/run.sh check <force_log.csv>", file=sys.stderr)
            return 2
        rows = load_rows(argv[1])
        print(f"==> {summarize(rows)}")
        checks = grade_log(rows)
        print(report(checks))
        return 0 if all(check.passed for check in checks) else 1
    showing = bool(argv) and argv[0] == "show"
    args, extra = parser().parse_known_args(argv[1:] if showing else argv)
    args.show = showing
    return run(args, extra)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
