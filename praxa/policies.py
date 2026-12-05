"""Arena policies that run on ``praxa.environments:PandaPhantomForce``.

``ForceSweepPolicy`` is the stock scripted sweep with the probe force read out every step.
``ForceTeleopPolicy`` is force-aware teleoperation: the operator steers the probe sideways
and sets a target force, and the policy holds that force by adjusting the probe's height.

Both print the force every control step, show it in the viewer when there is one, and write
a CSV log. ``praxa/run.sh`` builds the commands that run them.
"""

from __future__ import annotations

import atexit
import time
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg

from i4h_arena.policies.scan import ProbeSweepPolicy, ProbeSweepPolicyCfg
from praxa.arm_compliance import ArmCompliance
from praxa.monitor import ForceMonitor
from praxa.operator_input import KeyboardOperator, KeyInjector, OperatorCommand, ScriptedOperator
from praxa.phantom import locate_phantom, phantom_half_extents
from praxa.pressure_controller import PressureConfig
from praxa.probe_pose import pose_target_action, probe_pose_b
from praxa.scripts import SCRIPTS
from praxa.teleop_core import TeleopConfig, TeleopCore

HUD_HINT = "W A S D steer  ·  = / -  target force ±0.5 N  ·  P auto-pressure on/off  ·  Q / E height when off"

_IDLE = OperatorCommand()


@dataclass
class ForceSweepPolicyCfg(PolicyCfg):
    print_every: int = 1
    """Print the force every this many control steps; 0 prints nothing."""

    log_csv: str = ""
    """Where to write the CSV log; by default ``force_log.csv`` in the run directory."""

    no_hud: bool = False
    """Do not draw the force display in the viewer."""


@register_policy
class ForceSweepPolicy(PolicyBase[ForceSweepPolicyCfg]):
    """The stock rule-based sweep, with the probe contact force printed, displayed and logged."""

    name = "praxa_force_sweep"

    def __init__(self, config: ForceSweepPolicyCfg):
        super().__init__(config)
        self._sweep = ProbeSweepPolicy(ProbeSweepPolicyCfg())
        self._monitor: ForceMonitor | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._sweep.reset(env_ids)
        if self._monitor is not None:
            self._monitor.start_episode()

    def get_action(self, env: gym.Env, observation) -> torch.Tensor:
        if self._monitor is None:
            cfg = self.config
            self._monitor = ForceMonitor(
                env, log_csv=cfg.log_csv, print_every=cfg.print_every, hud=not cfg.no_hud, show_summary_at_exit=True
            )
        reading = self._monitor.measure()
        action = self._sweep.get_action(env, observation)
        self._monitor.report(reading, mode="SWEEP")
        return action

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.close()


@dataclass
class ForceTeleopPolicyCfg(PolicyCfg):
    operator: str = "keyboard"
    """Who drives: ``keyboard`` for a person in the viewer, or a script, ``selftest`` or ``demo``."""

    inject_keys: bool = False
    """Play the script by pressing the keys in the viewer, which tests the keyboard path itself."""

    target_n: float = 4.0
    """Target contact force when the session starts [N]."""

    manual_start: bool = False
    """Start with auto-pressure off."""

    steer_speed: float = 0.03
    """Sideways speed while a steering key is held [m/s]."""

    admittance: float = PressureConfig.admittance_m_per_ns
    """How fast the pressing depth changes per newton of force error while holding [m/(N s)]."""

    print_every: int = 1
    """Print the force every this many control steps; 0 prints nothing."""

    log_csv: str = ""
    """Where to write the CSV log; by default ``force_log.csv`` in the run directory."""

    no_hud: bool = False
    """Do not draw the force display in the viewer."""

    no_pacing: bool = False
    """Let the simulation run faster than real time when a person drives."""

    screenshot_every_s: float = 0.0
    """Save a picture of the viewer this often, in simulated seconds, next to the log; 0 saves none."""

    bmode: bool = False
    """Show a simulated B-mode ultrasound image for the probe's pose (needs ``praxa/setup_ultrasound.sh``)."""


@register_policy
class ForceTeleopPolicy(PolicyBase[ForceTeleopPolicyCfg]):
    """Sideways steering by the operator, contact force held by the controller."""

    name = "praxa_force_teleop"

    def __init__(self, config: ForceTeleopPolicyCfg):
        super().__init__(config)
        if config.operator != "keyboard" and config.operator not in SCRIPTS:
            raise ValueError(f"--operator must be keyboard or one of {sorted(SCRIPTS)}, not '{config.operator}'")
        self._core = TeleopCore(
            TeleopConfig(
                steer_speed_mps=config.steer_speed,
                auto_start=not config.manual_start,
                pressure=PressureConfig(target_n=config.target_n, admittance_m_per_ns=config.admittance),
            )
        )
        if config.inject_keys and config.operator == "keyboard":
            raise ValueError("--inject_keys needs a script: --operator selftest or demo")
        self._monitor: ForceMonitor | None = None
        self._script: ScriptedOperator | None = None
        self._keyboard: KeyboardOperator | None = None
        self._injector: KeyInjector | None = None
        self._half_extents: tuple[float, float, float] | None = None
        self._arm: ArmCompliance | None = None
        self._bmode = None
        self._bmode_window = None
        self._phantom = None
        self._orientation_target: torch.Tensor | None = None
        self._new_episode = True
        self._next_tick: float | None = None
        self._next_screenshot_s = 0.0
        self._screenshots = 0
        self._script_done_reported = False
        self._contact_stop_reported = False
        self._give_reported = False

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._new_episode = True
        if self._monitor is not None:
            self._monitor.start_episode()

    def get_action(self, env: gym.Env, observation) -> torch.Tensor:
        unwrapped = env.unwrapped
        if self._monitor is None:
            self._setup(unwrapped)
        dt = float(unwrapped.step_dt)
        self._pace(dt)

        reading = self._monitor.measure()
        position, orientation = probe_pose_b(unwrapped)
        if self._new_episode:
            phantom = locate_phantom(unwrapped, self._half_extents)
            self._core.start_episode(reading.position, phantom)
            self._phantom = phantom
            # The probe keeps the orientation the episode starts in: pointing straight down.
            self._orientation_target = orientation.clone()
            for operator in (self._script, self._keyboard):
                if operator is not None:
                    operator.restart()
            self._new_episode = False
            self._contact_stop_reported = False
            print(
                f"[praxa] phantom centre ({phantom.center[0]:.3f}, {phantom.center[1]:.3f}) m, "
                f"top at z={phantom.top_z:.3f} m; moving the probe over it",
                flush=True,
            )

        command = self._command()
        # Where the contact force pushes the probe through the arm's joint stiffness.
        give = self._arm.give(reading.force.normal_w)
        out = self._core.step(
            position=reading.position,
            # Regulate on the lightly smoothed force; check the cap on the raw control-step mean.
            force_n=reading.smoothed_n,
            cap_force_n=reading.force.normal_n,
            dt=dt,
            command=command,
            side_give=(give[0], give[1]),
        )

        if out.operating and not self._give_reported:
            self._give_reported = True
            rows = self._arm.matrix()
            print(
                "[praxa] the arm gives under a force on the probe tip, here by [mm/N] "
                + "; ".join(" ".join(f"{1000.0 * value:+.2f}" for value in row) for row in rows)
                + " (rows x y z of the tip, columns x y z of the force); the arm is aimed against it",
                flush=True,
            )
        if self._core.stopped_by_contact and not self._contact_stop_reported:
            self._contact_stop_reported = True
            print(
                "[praxa] the probe touched something before reaching the phantom: stopped, auto-pressure off. "
                "Steer clear, then press P.",
                flush=True,
            )

        target = position.clone()
        target[0] = torch.tensor(out.target_position, dtype=position.dtype, device=position.device)
        action = pose_target_action(position, orientation, target, self._orientation_target)

        self._monitor.report(
            reading,
            mode=out.mode,
            target_n=out.target_n,
            command_z_m=out.target_position[2],
            command_xy_m=out.steer_target,
            aim_xy_m=out.target_position[:2],
            in_contact=out.in_contact,
            tripped=out.tripped,
            trip_force_n=out.trip_force_n,
            at_floor=out.at_floor,
            segment=command.segment,
        )
        if self._bmode is not None:
            self._bmode.update(
                in_contact=out.operating and out.in_contact,
                tcp_position_b=reading.position,
                tcp_quat_b=reading.orientation,
                phantom_center_b=self._phantom.center,
                phantom_yaw_rad=self._phantom.yaw_rad,
            )
        self._after_step(reading.time_s)
        return action

    def close(self) -> None:
        if self._keyboard is not None:
            self._keyboard.close()
        if self._bmode is not None:
            self._bmode.close()
            self._bmode = None
        if self._bmode_window is not None:
            self._bmode_window.close()
            self._bmode_window = None
        if self._monitor is not None:
            self._monitor.close()

    # -- internals ---------------------------------------------------------

    def _command(self) -> OperatorCommand:
        # A script's clock starts when the operator takes over.
        scripted = _IDLE
        if self._script is not None and self._core.operating:
            scripted = self._script.command(self._core.operate_time_s)
        if self._keyboard is None:
            return scripted
        if self._injector is not None:
            # The script presses the keys; what is acted on is what the keyboard then reports.
            self._injector.apply(scripted)
        # A person's key presses are always read, so that none pile up during the approach.
        return replace(self._keyboard.command(), segment=scripted.segment)

    def _setup(self, env) -> None:
        cfg = self.config
        if env.num_envs != 1:
            raise RuntimeError(f"force teleoperation drives one environment, not {env.num_envs}")
        scripted = cfg.operator in SCRIPTS
        self._monitor = ForceMonitor(
            env,
            log_csv=cfg.log_csv,
            print_every=cfg.print_every,
            hud=not cfg.no_hud,
            band_n=(self._core.cfg.pressure.band_low_n, self._core.cfg.pressure.band_high_n),
            hard_cap_n=self._core.cfg.pressure.hard_cap_n,
            hint=f"scripted run: {cfg.operator}" if scripted else HUD_HINT,
            show_summary_at_exit=True,
        )
        if scripted:
            self._script = ScriptedOperator(SCRIPTS[cfg.operator])
            how = "pressing the keys in the viewer" if cfg.inject_keys else "commands given directly"
            print(f"[praxa] scripted operator '{cfg.operator}', {self._script.duration_s:.0f} s, {how}", flush=True)
        if not scripted or cfg.inject_keys:
            if not env.sim.has_gui:
                raise RuntimeError(
                    "the keyboard needs the viewer: run with LIVESTREAM=2 (or a display) and without "
                    "--headless, or use a scripted operator (praxa/run.sh selftest)"
                )
            self._keyboard = KeyboardOperator()
            if cfg.inject_keys:
                self._injector = KeyInjector()
            else:
                print(f"[praxa] keys: {self._keyboard.help_text}", flush=True)
        self._half_extents = phantom_half_extents(env)
        self._arm = ArmCompliance(env)
        if cfg.bmode:
            self._start_bmode(env)
        atexit.register(self.close)

    def _start_bmode(self, env) -> None:
        """Start the B-mode image if it can be shown or saved here. The scan runs without it otherwise."""
        from praxa import bmode  # noqa: PLC0415 - only when asked for
        from praxa.bmode_panel import BModeFeed  # noqa: PLC0415

        has_viewer = bool(getattr(env.sim, "has_gui", False))
        missing = bmode.available()
        if missing:
            print(f"[praxa] B-mode image: off; {missing}", flush=True)
            return
        if not has_viewer and self.config.screenshot_every_s <= 0.0:
            print("[praxa] B-mode image: off; there is no viewer to show it in", flush=True)
            return
        try:
            show = None
            if has_viewer:
                from praxa.bmode_view import BModeWindow  # noqa: PLC0415 - needs a running Kit

                self._bmode_window = BModeWindow()
                show = self._bmode_window.show
            log_path = Path(self._monitor.log_path).parent / "bmode_server.log"
            self._bmode = BModeFeed(bmode.BModeClient(log_path=log_path), show)
        except Exception as error:  # noqa: BLE001 - the image is an extra; the scan must run without it
            print(f"[praxa] B-mode image: off; {type(error).__name__}: {error}", flush=True)
            self._bmode = None
            return
        where = self._bmode_window.placement if self._bmode_window is not None else "saved pictures only"
        print(f"[praxa] B-mode image: on, {where}; the ultrasound simulator takes a few seconds to start", flush=True)

    def _pace(self, dt: float) -> None:
        """Hold the simulation to real time while a person drives."""
        if self.config.no_pacing or self._script is not None:
            return
        now = time.perf_counter()
        if self._next_tick is None or now - self._next_tick > dt:
            # First step, or running behind: no debt to make up.
            self._next_tick = now
        elif self._next_tick > now:
            time.sleep(self._next_tick - now)
        self._next_tick += dt

    def _after_step(self, time_s: float) -> None:
        cfg = self.config
        if cfg.screenshot_every_s > 0.0 and time_s >= self._next_screenshot_s:
            from praxa.hud import capture_viewer  # noqa: PLC0415 - needs a running Kit

            folder = Path(self._monitor.log_path).parent / "screenshots"
            name = f"{self._screenshots:03d}_{time_s:06.1f}s.png"
            if self._bmode is not None:
                self._bmode.save(folder / f"bmode_{name}")
            if self._monitor.has_viewer:
                capture_viewer(folder / f"viewer_{name}")
            self._screenshots += 1
            self._next_screenshot_s = time_s + cfg.screenshot_every_s
        if self._script is not None and self._script.finished and not self._script_done_reported:
            self._script_done_reported = True
            if self._injector is not None:
                self._injector.release_all()
            print(f"[praxa] script finished; {self._monitor.summary()}", flush=True)
