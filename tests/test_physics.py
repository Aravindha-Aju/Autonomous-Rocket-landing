"""Validate the physics engine against closed-form solutions."""
import dataclasses
import math

import pytest

from rocket_lander.config import G0, PhysicsConfig
from rocket_lander.physics import RocketPhysics


def make(**overrides) -> RocketPhysics:
    return RocketPhysics(dataclasses.replace(PhysicsConfig(), **overrides))


def run(rocket: RocketPhysics, throttle: float, gimbal: float, seconds: float, dt: float = 0.01):
    for _ in range(round(seconds / dt)):
        rocket.step(throttle, gimbal, dt)


def test_free_fall_matches_analytic():
    r = make(rho0=0.0, fuel_mass=0.0)
    r.reset(x=0, y=1000, vx=5, vy=-10, theta=0, omega=0)
    run(r, 0, 0, 4.0)
    t, g = 4.0, r.cfg.gravity
    assert r.state[1] == pytest.approx(1000 - 10 * t - 0.5 * g * t * t, abs=1e-6)
    assert r.state[3] == pytest.approx(-10 - g * t, abs=1e-9)
    assert r.state[0] == pytest.approx(5 * t, abs=1e-9)


def test_tsiolkovsky_rocket_equation():
    r = make(rho0=0.0, gravity=0.0)
    r.reset(0, 100, 0, 0, 0, 0)
    m0 = r.mass
    run(r, 1.0, 0.0, 5.0)
    expected_dv = r.cfg.isp * G0 * math.log(m0 / r.mass)
    assert r.state[3] == pytest.approx(expected_dv, rel=1e-6)


def test_fuel_burn_rate():
    r = make(rho0=0.0)
    r.reset(0, 100, 0, 0, 0, 0)
    run(r, 0.5, 0.0, 3.0)
    expected = 0.5 * r.cfg.max_thrust * 3.0 / (r.cfg.isp * G0)
    assert r.cfg.fuel_mass - r.fuel == pytest.approx(expected, rel=1e-9)


def test_fuel_exhaustion_cuts_thrust_and_never_negative():
    r = make(rho0=0.0, fuel_mass=50.0)
    r.reset(0, 100, 0, 0, 0, 0)
    run(r, 1.0, 0.0, 2.0)  # needs ~217 kg/s at full throttle, so the 50 kg run out quickly
    assert r.fuel == 0.0
    assert r.telemetry.thrust == 0.0
    assert r.mass == pytest.approx(r.cfg.dry_mass)


def test_terminal_velocity():
    # Constant density (huge scale height) so the closed-form terminal speed applies.
    r = make(scale_height=1e12, fuel_mass=0.0)
    r.reset(0, 1e6, 0, 0, 0, 0)
    run(r, 0, 0, 300.0, dt=0.05)
    expected = math.sqrt(2 * r.mass * r.cfg.gravity / (r.cfg.rho0 * r.cfg.cda_axial))
    assert -r.state[3] == pytest.approx(expected, rel=1e-3)


def test_hover_throttle_holds_altitude():
    r = make(rho0=0.0)
    r.reset(0, 500, 0, 0, 0, 0)
    throttle = r.mass * r.cfg.gravity / r.cfg.max_thrust
    r.step(throttle, 0.0, 0.01)
    # Net acceleration is ~0; the residual (~2e-6 m/s) is the vehicle getting lighter as it burns.
    assert abs(r.state[3]) < 1e-5


def test_gimbal_sign_and_torque_magnitude():
    r = make(rho0=0.0, gravity=0.0)
    r.reset(0, 500, 0, 0, 0, 0)
    gimbal = 0.1
    m = r.mass
    r.step(1.0, gimbal, 0.01)
    inertia = m * r.cfg.height ** 2 / 12
    expected_alpha = -r.cfg.engine_arm * r.cfg.max_thrust * math.sin(gimbal) / inertia
    assert r.state[5] / 0.01 == pytest.approx(expected_alpha, rel=1e-2)
    assert r.state[2] < 0  # thrust vector tilted CCW pushes the vehicle toward -x


def test_tilted_thrust_direction():
    r = make(rho0=0.0, gravity=0.0)
    r.reset(0, 500, 0, 0, 0.2, 0)  # nose tilted toward -x
    r.step(1.0, 0.0, 0.01)
    assert r.state[2] < 0 < r.state[3]
    assert r.state[2] / r.state[3] == pytest.approx(-math.tan(0.2), rel=1e-3)


def test_energy_conservation_without_drag_or_thrust():
    r = make(rho0=0.0, fuel_mass=0.0)
    r.reset(0, 1000, 3, -20, 0, 0)
    e0 = 0.5 * (3 ** 2 + 20 ** 2) + r.cfg.gravity * 1000
    run(r, 0, 0, 5.0)
    e1 = 0.5 * (r.state[2] ** 2 + r.state[3] ** 2) + r.cfg.gravity * r.state[1]
    assert e1 == pytest.approx(e0, rel=1e-9)


def test_contact_geometry():
    r = make()
    h = r.cfg.height
    r.reset(0, h / 2 + 5, 0, 0, 0, 0)
    assert r.lowest_point_height() == pytest.approx(5.0)
    assert not r.in_contact()
    left, right = r.feet()
    assert left[0] == pytest.approx(-r.cfg.leg_span / 2) and right[0] == pytest.approx(r.cfg.leg_span / 2)
    r.reset(0, h / 2, 0, 0, 0, 0)
    assert r.in_contact()
    r.reset(0, 100, 0, 0, math.pi, 0)  # flipped: nose is now the lowest point
    assert r.lowest_point_height() == pytest.approx(100 - h / 2)


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        make(dry_mass=-1.0)
