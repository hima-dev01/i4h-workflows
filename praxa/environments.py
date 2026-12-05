"""The stock PandaPhantom scene plus a probe contact-force sensor, as an Arena external environment.

Options, all off by default so that the scene is the stock one: ``--free_scan`` (no success
termination), ``--fixed_phantom`` (no pose randomization), ``--gel_friction`` (a low friction
coefficient between probe and phantom), ``--tissue_stiffness`` (a spring-like contact in
place of the rigid one), ``--joint_armature`` (rotor inertia on the arm joints) and
``--scan_view`` (viewer camera close to the phantom).

Arena's runners load it by class path, under the stock scene's name::

    arena/.venv/bin/python -m isaaclab_arena.evaluation.policy_runner ... \\
        --external_environment_class_path praxa.environments:PandaPhantomForce panda_phantom

Nothing in ``arena/`` changes: the scene, robot, phantom and task are the ones
``./run.sh ultrasound_liver_scan`` runs. ``praxa/run.sh`` builds these commands.
"""

from __future__ import annotations

import argparse
from typing import Any

from i4h_arena.assets.config_asset import ConfigAsset
from i4h_arena.environments import SceneEnvironment
from praxa.contact_material import add_contact_material_event
from praxa.force_sensor import PROBE_CONTACT, probe_contact_sensor_cfg

#: Viewer camera for scanning: position and aim point in the world frame [m].
SCAN_VIEW_EYE = (1.40, 0.70, 0.80)
SCAN_VIEW_LOOKAT = (0.62, -0.08, 0.32)


class PandaPhantomForce(SceneEnvironment):
    """PandaPhantom with ``probe_contact``: the phantom's contact force on the probe."""

    name = "panda_phantom"

    def get_env(self, args_cli: argparse.Namespace) -> Any:
        arena_env = super().get_env(args_cli)
        arena_env.scene.add_asset(ConfigAsset(PROBE_CONTACT, probe_contact_sensor_cfg()))
        configure = arena_env.env_cfg_callback
        free_scan = bool(getattr(args_cli, "free_scan", False))
        fixed_phantom = bool(getattr(args_cli, "fixed_phantom", False))
        gel_friction = getattr(args_cli, "gel_friction", None)
        tissue_stiffness = getattr(args_cli, "tissue_stiffness", None)
        tissue_damping = getattr(args_cli, "tissue_damping", None)
        joint_armature = getattr(args_cli, "joint_armature", None)
        scan_view = bool(getattr(args_cli, "scan_view", False))

        def env_cfg_callback(env_cfg: Any) -> Any:
            env_cfg = configure(env_cfg)
            # One sensor reading per physics step, so a control step can average all of its own.
            getattr(env_cfg.scene, PROBE_CONTACT).history_length = env_cfg.decimation
            if gel_friction is not None or tissue_stiffness is not None:
                add_contact_material_event(env_cfg.events, gel_friction, tissue_stiffness, tissue_damping)
            if joint_armature is not None:
                # The stock joints have none. Joints 1 and 3 are then two stiff drives on either
                # side of a link with almost no inertia about their nearly common axis, which the
                # contact solver does not resolve: under an 8 N press that link creeps round and
                # the probe is pushed up to 17 mm off course.
                for actuator in env_cfg.scene.robot.actuators.values():
                    actuator.armature = joint_armature
            if scan_view:
                # The stock view looks at the robot base from 2.2 m; this one looks at the phantom
                # from 1.2 m, aimed above it so that it sits in the lower half of the picture.
                env_cfg.viewer.eye = SCAN_VIEW_EYE
                env_cfg.viewer.lookat = SCAN_VIEW_LOOKAT
            if free_scan:
                # The stock task ends the episode once its scripted-sweep criteria are met, which
                # would reset the scene under an operator in the middle of a scan.
                env_cfg.terminations.success = None
            if fixed_phantom:
                # The stock reset moves the phantom up to 15 cm and turns it up to 90 degrees.
                env_cfg.events.reset_object_position = None
            return env_cfg

        arena_env.env_cfg_callback = env_cfg_callback
        return arena_env

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        super().add_cli_args(parser)
        parser.add_argument(
            "--free_scan",
            action="store_true",
            default=False,
            help="Drop the stock task's success termination, so an episode ends only at its step budget.",
        )
        parser.add_argument(
            "--fixed_phantom",
            action="store_true",
            default=False,
            help="Keep the phantom at its default pose instead of randomizing it at every reset.",
        )
        parser.add_argument(
            "--gel_friction",
            type=float,
            default=None,
            help="Friction coefficient between probe and phantom, as with ultrasound gel (try 0.1). "
            "Without it the stock scene's dry contact applies, which measures 0.5.",
        )
        parser.add_argument(
            "--tissue_stiffness",
            type=float,
            default=None,
            help="Make the phantom's contact a spring of this stiffness per contact point [N/m], as on soft "
            "tissue. Without it the contact is rigid, as in the stock scene.",
        )
        parser.add_argument(
            "--joint_armature",
            type=float,
            default=None,
            help="Rotor inertia added to every arm joint, as a geared motor has [kg m^2] (try 0.1). "
            "Without it the stock joints have none.",
        )
        parser.add_argument(
            "--scan_view",
            action="store_true",
            default=False,
            help="Start the viewer's camera close to the phantom instead of looking at the robot base.",
        )
        parser.add_argument(
            "--tissue_damping",
            type=float,
            default=None,
            help="Damping of that spring per contact point [N s/m]; used only with --tissue_stiffness.",
        )
