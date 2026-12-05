"""Contact between probe and phantom: ultrasound gel and soft tissue, as a physics material.

The stock phantom is a rigid body in dry contact (its friction measures 0.5). A rigid
probe on a rigid phantom gives force spikes whenever the contact points shift, and dry
friction makes the probe stick when it is steered. This module puts one physics material
on the phantom's colliders that can give the contact

- a low friction coefficient, as with gel, and
- a spring and damper in place of the rigid constraint (PhysX compliant contact), so that
  the force grows with how far the probe is pressed in, as it does on tissue.

The material is written to the stage before the simulation starts (a ``prestartup`` event),
so it is part of the scene whenever the physics is built from it.
"""

from __future__ import annotations

from typing import Any

from praxa.force_sensor import PHANTOM

MATERIAL_NAME = "praxa_contact_material"
#: Friction of the stock scene's dry contact, kept when no gel is asked for.
DRY_FRICTION = 0.5


def add_contact_material_event(
    events_cfg: Any, friction: float | None, stiffness: float | None, damping: float | None
) -> None:
    """Add the prestartup event that binds the material to the phantom.

    Args:
        events_cfg: The environment's events configuration.
        friction: Probe-phantom friction coefficient, or ``None`` for the stock dry contact.
        stiffness: Contact spring stiffness per contact point [N/m], or ``None`` for a rigid contact.
        damping: Contact damping per contact point [N s/m]; used only with ``stiffness``.
    """
    from isaaclab.managers import EventTermCfg  # noqa: PLC0415 - needs a running Kit

    if friction is not None and not 0.0 <= friction <= 2.0:
        raise ValueError(f"the friction coefficient must be between 0 and 2, not {friction}")
    if stiffness is not None and stiffness <= 0.0:
        raise ValueError(f"the contact stiffness must be positive, not {stiffness}")
    events_cfg.praxa_contact_material = EventTermCfg(
        func=bind_contact_material,
        mode="prestartup",
        params={"friction": friction, "stiffness": stiffness, "damping": damping},
    )


def bind_contact_material(
    env: Any, env_ids: Any, friction: float | None, stiffness: float | None, damping: float | None
) -> None:
    """Prestartup event: write the material and bind it to every collider of the phantom."""
    from isaaclab.sim.spawners.materials import spawn_rigid_body_material  # noqa: PLC0415 - needs a running Kit
    from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg  # noqa: PLC0415
    from pxr import Usd, UsdPhysics, UsdShade  # noqa: PLC0415

    compliant = stiffness is not None
    cfg = PhysxRigidBodyMaterialCfg(
        static_friction=DRY_FRICTION if friction is None else friction,
        dynamic_friction=DRY_FRICTION if friction is None else friction,
        restitution=0.0,
        # The probe keeps its own material, so the pair is combined: the lower friction is the
        # gel's, and the phantom's spring and damper are used as they are.
        friction_combine_mode="min",
        compliant_contact_stiffness=stiffness,
        compliant_contact_damping=(damping or 0.0) if compliant else None,
        restitution_combine_mode="min" if compliant else None,
        damping_combine_mode="max" if compliant else None,
    )
    stage = env.sim.stage
    for env_path in env.scene.env_prim_paths:
        root = stage.GetPrimAtPath(f"{env_path}/{PHANTOM}")
        if not root.IsValid():
            raise RuntimeError(f"no phantom at {env_path}/{PHANTOM} to bind the contact material to")
        material_path = f"{env_path}/{PHANTOM}/{MATERIAL_NAME}"
        spawn_rigid_body_material(material_path, cfg)
        material = UsdShade.Material(stage.GetPrimAtPath(material_path))
        colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise RuntimeError(f"the phantom at {root.GetPath()} has no colliders to bind the contact material to")
        for prim in colliders:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
            )
    contact = f"spring {stiffness:g} N/m, damper {damping or 0.0:g} N s/m per contact point" if compliant else "rigid"
    print(
        f"[praxa] phantom contact material: friction {cfg.static_friction:g}, {contact}; "
        f"bound to {len(colliders)} collider(s)",
        flush=True,
    )
