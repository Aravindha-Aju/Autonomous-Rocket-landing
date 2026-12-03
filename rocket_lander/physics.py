"""Custom 2D rigid-body physics for a gimballed, throttleable rocket.

Frame: x is horizontal, y is altitude (y = 0 is the pad surface), and ``theta`` is the
tilt of the body axis from vertical, counter-clockwise positive. The body "up" axis is
``u = (-sin(theta), cos(theta))``; the engine sits at the base of the vehicle.

The state vector ``[x, y, vx, vy, theta, omega, fuel]`` is integrated with classical RK4.
Controls (throttle, gimbal) are held constant across a step, which makes the thrust
and propellant burn rate constant within it.

Modelled effects
  * gravity (constant)
  * thrust with gimbal deflection and the resulting torque about the centre of mass
  * propellant consumption  mdot = T / (Isp * g0)  -> mass decreases, inertia follows
  * moment of inertia of a uniform slender rod, I = m L^2 / 12
  * quadratic aerodynamic drag with exponential atmosphere density and an
    angle-dependent drag area (small axial, large lateral)
Not modelled: aerodynamic torque, centre-of-mass shift as fuel burns, thrust change with
ambient pressure, ground-contact dynamics (touchdown ends the episode).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, hypot, sin

from .config import G0, PhysicsConfig

State = list  # [x, y, vx, vy, theta, omega, fuel]


@dataclass
class Telemetry:
    """Forces and quantities from the last physics step, for HUDs and logging."""

    thrust: float = 0.0  # N
    throttle: float = 0.0  # effective throttle actually applied (0..1)
    gimbal: float = 0.0  # rad
    drag: float = 0.0  # N, magnitude
    torque: float = 0.0  # N m
    fuel_used: float = 0.0  # kg burnt in the last step


class RocketPhysics:
    """Integrates the rocket state forward in time."""

    def __init__(self, cfg: PhysicsConfig) -> None:
        if cfg.dry_mass <= 0 or cfg.max_thrust < 0 or cfg.isp <= 0 or cfg.height <= 0:
            raise ValueError("dry_mass, height, isp must be positive and max_thrust non-negative")
        self.cfg = cfg
        self.state: State = [0.0, cfg.height, 0.0, 0.0, 0.0, 0.0, cfg.fuel_mass]
        self.telemetry = Telemetry()
        self.time = 0.0

    # ------------------------------------------------------------------ setup
    def reset(self, x: float, y: float, vx: float, vy: float, theta: float,
              omega: float, fuel: float | None = None) -> None:
        fuel = self.cfg.fuel_mass if fuel is None else fuel
        self.state = [x, y, vx, vy, theta, omega, max(0.0, fuel)]
        self.telemetry = Telemetry()
        self.time = 0.0

    # ------------------------------------------------------------- properties
    @property
    def mass(self) -> float:
        return self.cfg.dry_mass + self.state[6]

    @property
    def fuel(self) -> float:
        return self.state[6]

    def base_center(self) -> tuple[float, float]:
        """Position of the centre of the base (the engine exit)."""
        x, y, th = self.state[0], self.state[1], self.state[4]
        half = self.cfg.height / 2.0
        return x + half * sin(th), y - half * cos(th)

    def feet(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """World positions of the left and right landing feet."""
        bx, by = self.base_center()
        th = self.state[4]
        hs = self.cfg.leg_span / 2.0
        return (bx - hs * cos(th), by - hs * sin(th)), (bx + hs * cos(th), by + hs * sin(th))

    def lowest_point_height(self) -> float:
        """Height of the lowest of both feet and the nose tip (handles flipped vehicles)."""
        y, th = self.state[1], self.state[4]
        nose_y = y + (self.cfg.height / 2.0) * cos(th)
        (_, y1), (_, y2) = self.feet()
        return min(y1, y2, nose_y)

    def in_contact(self) -> bool:
        return self.lowest_point_height() <= 0.0

    def speed(self) -> float:
        return hypot(self.state[2], self.state[3])

    # --------------------------------------------------------------- dynamics
    def _drag_force(self, y: float, vx: float, vy: float, th: float) -> tuple[float, float]:
        c = self.cfg
        speed = hypot(vx, vy)
        if speed < 1e-9:
            return 0.0, 0.0
        rho = c.rho0 * exp(-max(y, 0.0) / c.scale_height)
        cos_a = max(-1.0, min(1.0, (-vx * sin(th) + vy * cos(th)) / speed))  # angle to body axis
        sin_a = (1.0 - cos_a * cos_a) ** 0.5
        cda = c.cda_axial * abs(cos_a) + c.cda_lateral * sin_a
        k = -0.5 * rho * cda * speed
        return k * vx, k * vy

    @staticmethod
    def _torque(arm: float, th: float, fx: float, fy: float) -> float:
        """z-torque of the engine force about the COM: r_engine x F, r_engine = arm*(sin th, -cos th)."""
        return arm * (sin(th) * fy + cos(th) * fx)

    def _derivatives(self, s: State, thrust: float, gimbal: float) -> State:
        c = self.cfg
        _, y, vx, vy, th, om, fuel = s
        m = c.dry_mass + fuel
        ang = th + gimbal  # thrust direction relative to vertical
        fx, fy = -thrust * sin(ang), thrust * cos(ang)
        torque = self._torque(c.engine_arm, th, fx, fy)
        dx, dy = self._drag_force(y, vx, vy, th)
        inertia = m * c.height ** 2 / 12.0
        return [vx, vy, (fx + dx) / m, (fy + dy) / m - c.gravity, om, torque / inertia,
                -thrust / (c.isp * G0)]

    def step(self, throttle: float, gimbal: float, dt: float) -> Telemetry:
        """Advance one RK4 step. ``throttle`` in [0, 1], ``gimbal`` in [-max_gimbal, max_gimbal]."""
        c = self.cfg
        throttle = min(1.0, max(0.0, throttle))
        gimbal = min(c.max_gimbal, max(-c.max_gimbal, gimbal))
        # Never burn more propellant than is left: cut the throttle on the final step.
        burn_per_throttle = c.max_thrust / (c.isp * G0)
        if burn_per_throttle > 0:
            throttle = min(throttle, self.state[6] / (burn_per_throttle * dt))
        thrust = throttle * c.max_thrust

        s = self.state
        k1 = self._derivatives(s, thrust, gimbal)
        k2 = self._derivatives([a + 0.5 * dt * b for a, b in zip(s, k1)], thrust, gimbal)
        k3 = self._derivatives([a + 0.5 * dt * b for a, b in zip(s, k2)], thrust, gimbal)
        k4 = self._derivatives([a + dt * b for a, b in zip(s, k3)], thrust, gimbal)
        new = [a + dt / 6.0 * (b + 2 * c2 + 2 * d + e)
               for a, b, c2, d, e in zip(s, k1, k2, k3, k4)]
        new[6] = max(0.0, new[6])

        ang = new[4] + gimbal
        torque = self._torque(c.engine_arm, new[4], -thrust * sin(ang), thrust * cos(ang))
        dfx, dfy = self._drag_force(new[1], new[2], new[3], new[4])
        self.telemetry = Telemetry(thrust, throttle, gimbal, hypot(dfx, dfy), torque, s[6] - new[6])
        self.state = new
        self.time += dt
        return self.telemetry
