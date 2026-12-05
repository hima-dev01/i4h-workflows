"""CPU tests of the pressure controller against the probe-on-a-surface model in :mod:`praxa.tests.plant`."""

from __future__ import annotations

import pytest

from praxa.pressure_controller import Mode, PressureConfig, PressureController
from praxa.tests.plant import DT, Plant


def run(controller: PressureController, plant: Plant, seconds: float, surface_speed: float = 0.0, **step_kwargs):
    history = []
    for _ in range(round(seconds / DT)):
        status = controller.step(force_n=plant.force, z_measured=plant.z, dt=DT, **step_kwargs)
        plant.surface += surface_speed * DT
        plant.step(status.z_target_m)
        history.append((status, plant.force, plant.z))
    return history


def forces(history) -> list[float]:
    return [force for _status, force, _z in history]


def holding(target_n: float = 4.0, **plant_kwargs) -> tuple[PressureController, Plant]:
    """A controller that has settled on the surface at ``target_n``."""
    controller = PressureController(PressureConfig(target_n=target_n), auto=True)
    plant = Plant(z=0.19, surface=0.186, **plant_kwargs)
    controller.reset(plant.z)
    run(controller, plant, 6.0)
    assert controller.mode is Mode.HOLD
    return controller, plant


def test_seeks_touches_down_gently_and_holds_the_target_force():
    cfg = PressureConfig(target_n=4.0, seek_slow_below_m=0.197)
    controller = PressureController(cfg, auto=True)
    plant = Plant(z=0.215, surface=0.186)
    controller.reset(plant.z)
    history = run(controller, plant, 10.0)

    assert history[0][0].mode is Mode.SEEK
    assert history[-1][0].mode is Mode.HOLD
    assert forces(history)[-1] == pytest.approx(4.0, abs=0.02)
    # Landing and settling stay inside the green band's upper edge.
    assert max(forces(history)) < cfg.band_high_n
    assert not any(status.tripped for status, _force, _z in history)
    touchdown = next(i for i, force in enumerate(forces(history)) if force > 0.0)
    assert touchdown * DT < 5.0
    settled = next(i for i in range(touchdown, len(history)) if abs(history[i][1] - 4.0) < 0.2)
    assert (settled - touchdown) * DT < 1.5


def test_seek_is_fast_above_the_slow_zone_and_slow_inside_it():
    cfg = PressureConfig(seek_slow_below_m=0.30)
    controller = PressureController(cfg, auto=True)
    plant = Plant(z=0.60, surface=0.0)
    controller.reset(plant.z)
    run(controller, plant, 2.0)
    start = plant.z
    run(controller, plant, 2.0)
    # The 3 mm lead limit holds the fast descent to lead / lag = 14 mm/s on this arm.
    assert (start - plant.z) / 2.0 == pytest.approx(cfg.seek_lead_max_m / plant.time_constant, rel=0.1)

    run(controller, plant, 40.0)
    assert plant.z < 0.30
    start = plant.z
    run(controller, plant, 2.0)
    assert (start - plant.z) / 2.0 == pytest.approx(cfg.seek_speed_mps, rel=0.1)


@pytest.mark.parametrize("stiffness", [300.0, 900.0, 4000.0])
def test_hold_is_stable_across_contact_stiffness(stiffness):
    controller = PressureController(PressureConfig(target_n=4.0), auto=True)
    plant = Plant(z=0.19, surface=0.186, stiffness=stiffness)
    controller.reset(plant.z)
    history = run(controller, plant, 20.0)
    tail = forces(history)[-100:]
    assert max(tail) - min(tail) < 0.05
    assert tail[-1] == pytest.approx(4.0, abs=0.05)
    assert max(forces(history)) < 15.0


@pytest.mark.parametrize("surface_speed", [0.005, -0.005])
def test_hold_rides_a_surface_that_rises_or_falls_under_the_probe(surface_speed):
    # Steering sideways across a slope moves the surface under the probe.
    controller, plant = holding(4.0)
    history = run(controller, plant, 3.0, surface_speed=surface_speed)
    assert all(status.mode is Mode.HOLD for status, _force, _z in history)
    assert all(2.0 <= force <= 6.0 for force in forces(history))
    assert forces(history)[-1] == pytest.approx(4.0, abs=0.1)
    assert abs(plant.z - plant.surface) < 1e-9


def test_dial_moves_in_half_newton_steps_and_stops_at_its_limits():
    controller = PressureController(PressureConfig(target_n=4.0))
    assert controller.dial(+1) == pytest.approx(4.5)
    assert controller.dial(-2) == pytest.approx(3.5)
    for _ in range(100):
        controller.dial(+1)
    assert controller.target_n == pytest.approx(controller.cfg.target_max_n)
    assert controller.target_n < controller.cfg.hard_cap_n
    for _ in range(100):
        controller.dial(-1)
    assert controller.target_n == pytest.approx(controller.cfg.target_min_n)


def test_force_follows_the_dial_while_holding():
    controller, plant = holding(4.0)
    controller.dial(+4)  # 6.0 N
    history = run(controller, plant, 3.0)
    assert plant.force == pytest.approx(6.0, abs=0.05)
    # No overshoot on the way up.
    assert max(forces(history)) < 6.2
    controller.dial(-8)  # 2.0 N
    history = run(controller, plant, 3.0)
    assert plant.force == pytest.approx(2.0, abs=0.05)
    assert min(forces(history)) > 1.8


def test_the_highest_dial_setting_holds_without_tripping_the_cap():
    controller, plant = holding(4.0)
    for _ in range(100):
        controller.dial(+1)
    history = run(controller, plant, 5.0)
    assert plant.force == pytest.approx(controller.cfg.target_max_n, abs=0.1)
    assert controller.trip_count == 0
    assert max(forces(history)) < controller.cfg.hard_cap_n


def test_hard_cap_retracts_and_latches_until_reengaged():
    controller, plant = holding(4.0)
    cfg = controller.cfg
    trip_height = plant.z

    # Something pushes back hard for one step (the patient moves): the force passes the cap.
    status = controller.step(force_n=plant.force, z_measured=plant.z, dt=DT)
    plant.step(status.z_target_m, disturbance_n=13.0)
    assert plant.force > cfg.hard_cap_n

    history = run(controller, plant, 0.2)
    assert history[0][0].mode is Mode.RETRACT
    assert history[0][0].tripped
    assert history[0][0].trip_force_n > cfg.hard_cap_n
    # Pressing stops on the trip step itself.
    assert history[0][1] == 0.0

    run(controller, plant, 4.0)
    assert controller.mode is Mode.MANUAL
    assert controller.tripped
    assert not controller.auto
    assert controller.trip_count == 1
    assert plant.z >= trip_height + cfg.retract_height_m - 0.005
    assert plant.force == 0.0

    # It does not come back down by itself.
    before = plant.z
    run(controller, plant, 3.0)
    assert plant.z == pytest.approx(before, abs=0.002)

    controller.engage()
    assert not controller.tripped
    run(controller, plant, 14.0)
    assert controller.mode is Mode.HOLD
    assert plant.force == pytest.approx(4.0, abs=0.05)


def test_force_exactly_at_the_cap_trips():
    controller = PressureController(PressureConfig(), auto=True)
    controller.reset(0.2)
    assert controller.step(force_n=14.99, z_measured=0.2, dt=DT).mode is not Mode.RETRACT
    assert controller.step(force_n=15.0, z_measured=0.2, dt=DT).mode is Mode.RETRACT


def test_cap_uses_the_unsmoothed_force_when_given():
    controller = PressureController(PressureConfig(), auto=True)
    controller.reset(0.2)
    status = controller.step(force_n=4.0, cap_force_n=16.0, z_measured=0.2, dt=DT)
    assert status.mode is Mode.RETRACT
    assert status.trip_force_n == pytest.approx(16.0)


def test_cap_also_protects_manual_mode():
    cfg = PressureConfig()
    controller = PressureController(cfg, auto=False)
    plant = Plant(z=0.19, surface=0.186)
    controller.reset(plant.z)
    # The operator leans on the lower key the whole time, through the trip and after it.
    history = run(controller, plant, 6.0, manual_direction=-1.0)
    assert any(status.tripped for status, _force, _z in history)
    assert controller.trip_count == 1
    # Lowering stays locked after the trip, so the probe is still up and clear.
    assert plant.z > plant.surface + 0.02
    assert plant.force == 0.0

    # Raising is still allowed, and re-engaging then disengaging hands manual lowering back.
    top = plant.z
    run(controller, plant, 1.0, manual_direction=+1.0)
    assert plant.z > top
    controller.engage()
    controller.disengage()
    assert not controller.tripped
    before = plant.z
    run(controller, plant, 0.5, manual_direction=-1.0)
    assert plant.z < before


def test_operator_commands_are_ignored_while_retracting():
    controller = PressureController(PressureConfig(), auto=True)
    controller.reset(0.2)
    controller.step(force_n=20.0, z_measured=0.2, dt=DT)
    assert controller.mode is Mode.RETRACT
    controller.engage()
    assert controller.mode is Mode.RETRACT
    controller.disengage()
    assert controller.mode is Mode.RETRACT
    assert controller.tripped


def test_lost_contact_follows_the_surface_down_slowly_and_lands_softly():
    controller, plant = holding(4.0)
    cfg = controller.cfg

    plant.surface -= 0.02  # the probe slides off a ledge
    history = run(controller, plant, 8.0)
    modes = [status.mode for status, _force, _z in history]
    assert Mode.SEEK in modes
    assert modes[-1] is Mode.HOLD
    assert plant.force == pytest.approx(4.0, abs=0.05)
    # It neither dives on the depth it was pressing with nor lands hard.
    speeds = [(a[2] - b[2]) / DT for a, b in zip(history, history[1:], strict=False)]
    assert max(speeds) < 0.025
    assert max(forces(history)) < cfg.band_high_n
    for status, _force, z in history:
        assert z - status.z_target_m <= cfg.hold_depth_max_m + 1e-9


def test_a_single_dropped_force_reading_does_not_end_the_hold():
    controller, plant = holding(4.0)
    status = controller.step(force_n=0.0, z_measured=plant.z, dt=DT)
    assert status.mode is Mode.HOLD
    plant.step(status.z_target_m)
    history = run(controller, plant, 1.0)
    assert all(status.mode is Mode.HOLD for status, _force, _z in history)
    assert max(forces(history)) < 5.0


def test_seek_stops_at_the_floor_and_reports_it():
    cfg = PressureConfig(floor_m=0.15)
    controller = PressureController(cfg, auto=True)
    plant = Plant(z=0.17, surface=0.0)
    controller.reset(plant.z)
    history = run(controller, plant, 12.0)
    assert history[-1][0].at_floor
    assert history[-1][0].mode is Mode.SEEK
    assert plant.z == pytest.approx(0.15, abs=0.002)
    assert min(z for _status, _force, z in history) >= 0.15 - 1e-6


def test_hold_does_not_follow_a_falling_surface_below_the_floor():
    controller = PressureController(PressureConfig(floor_m=0.15), auto=True)
    plant = Plant(z=0.19, surface=0.186)
    controller.reset(plant.z)
    run(controller, plant, 6.0)
    assert controller.mode is Mode.HOLD
    lowest_target = 1.0
    for _ in range(400):
        # The surface sinks 25 mm/s for 2 s, as when the probe slides down the phantom's side.
        plant.surface = max(plant.surface - 0.025 * DT, 0.12)
        status = controller.step(force_n=plant.force, z_measured=plant.z, dt=DT)
        plant.step(status.z_target_m)
        lowest_target = min(lowest_target, status.z_target_m)
    assert lowest_target >= 0.15 - 1e-9
    assert plant.z >= 0.15 - 0.002
    assert status.at_floor
    assert plant.force < 0.3


def test_manual_moves_with_the_keys_and_holds_still_without_them():
    controller = PressureController(PressureConfig(), auto=False)
    plant = Plant(z=0.30, surface=0.0)
    controller.reset(plant.z)
    run(controller, plant, 1.0)
    assert plant.z == pytest.approx(0.30, abs=1e-6)
    run(controller, plant, 2.0, manual_direction=+1.0)
    assert plant.z > 0.32
    top = plant.z
    run(controller, plant, 2.0, manual_direction=-1.0)
    assert plant.z < top - 0.02


def test_manual_target_stays_on_a_leash_when_the_probe_is_blocked():
    cfg = PressureConfig(hard_cap_n=1000.0, target_max_n=10.0)
    controller = PressureController(cfg, auto=False)
    plant = Plant(z=0.20, surface=0.20)
    controller.reset(plant.z)
    history = run(controller, plant, 5.0, manual_direction=-1.0)
    for status, _force, z in history:
        assert z - status.z_target_m <= cfg.manual_lead_max_m + 1e-9


def test_engaging_while_already_pressing_takes_over_without_a_jump():
    cfg = PressureConfig(target_n=4.0, manual_speed_mps=0.004)
    controller = PressureController(cfg, auto=False)
    plant = Plant(z=0.19, surface=0.186)
    controller.reset(plant.z)
    # Lower by hand, slowly, until the probe presses at about 6 N, then let go of the key.
    while plant.force < 6.0:
        status = controller.step(force_n=plant.force, z_measured=plant.z, dt=DT, manual_direction=-1.0)
        plant.step(status.z_target_m)
    run(controller, plant, 0.5)
    before = plant.force
    controller.engage()
    history = run(controller, plant, 3.0)
    assert history[0][0].mode is Mode.HOLD
    assert abs(history[0][1] - before) < 0.3
    assert plant.force == pytest.approx(4.0, abs=0.05)
    assert max(forces(history)) <= before + 0.3


def test_toggle_switches_between_manual_and_auto():
    controller = PressureController(PressureConfig(), auto=False)
    controller.reset(0.3)
    assert controller.mode is Mode.MANUAL
    controller.toggle()
    assert controller.mode is Mode.SEEK
    controller.toggle()
    assert controller.mode is Mode.MANUAL


def test_in_band_reports_the_green_band():
    controller = PressureController(PressureConfig(), auto=False)
    controller.reset(0.3)
    assert not controller.step(force_n=1.9, z_measured=0.3, dt=DT).in_band
    assert controller.step(force_n=2.0, z_measured=0.3, dt=DT).in_band
    assert controller.step(force_n=6.0, z_measured=0.3, dt=DT).in_band
    assert not controller.step(force_n=6.1, z_measured=0.3, dt=DT).in_band


def test_configuration_that_puts_the_dial_on_the_cap_is_rejected():
    with pytest.raises(ValueError):
        PressureController(PressureConfig(target_max_n=15.0, hard_cap_n=15.0))
