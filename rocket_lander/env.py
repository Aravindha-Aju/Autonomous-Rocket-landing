"""Gymnasium environment: autonomous vertical rocket landing.

Observation (8 floats, roughly unit scale)
    [x/100 m, base_altitude/500 m, vx/30 m/s, vy/60 m/s, theta/0.3 rad, omega/0.5 rad/s,
     fuel_fraction, throttle_applied]
Action (2 floats in [-1, 1])
    [0] throttle: clip(a, 0, 1), so the negative half of the range means engine off
    [1] gimbal:   mapped linearly to [-max_gimbal, +max_gimbal]

An episode ends on touchdown (``terminated``; success only if every landing limit in
``EnvConfig`` is met), on leaving the allowed volume (``terminated``), or after
``max_steps`` decisions (``truncated``). The final ``info`` dict carries ``outcome`` and a
``landing`` record used by ``evaluate.py``.
"""
from __future__ import annotations

from collections import deque
from math import sqrt
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from .physics import RocketPhysics

# Fixed observation scales (not learned, so training and evaluation always agree).
_X_SCALE, _Y_SCALE, _VX_SCALE, _VY_SCALE, _TH_SCALE, _OM_SCALE = 100.0, 500.0, 30.0, 60.0, 0.3, 0.5


class RocketLandingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None) -> None:
        super().__init__()
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unsupported render_mode '{render_mode}'")
        self.cfg = config or EnvConfig()
        if self.cfg.action_repeat < 1 or self.cfg.dt <= 0:
            raise ValueError("action_repeat must be >= 1 and dt > 0")
        self.render_mode = render_mode
        self.physics = RocketPhysics(self.cfg.physics)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(8,), dtype=np.float32)
        self.trail: deque[tuple[float, float]] = deque(maxlen=3000)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.fuel_used = 0.0
        self.outcome: str | None = None
        self._prev_potential = 0.0
        self._renderer = None

    # ------------------------------------------------------------------ helpers
    @property
    def sim_time(self) -> float:
        return self.physics.time

    def _altitude(self) -> float:
        return max(0.0, self.physics.lowest_point_height())

    def _obs(self) -> np.ndarray:
        x, _, vx, vy, th, om, fuel = self.physics.state
        th = (th + np.pi) % (2 * np.pi) - np.pi
        obs = [x / _X_SCALE, self._altitude() / _Y_SCALE, vx / _VX_SCALE, vy / _VY_SCALE,
               th / _TH_SCALE, om / _OM_SCALE, fuel / self.cfg.physics.fuel_mass,
               self.physics.telemetry.throttle]
        return np.clip(np.asarray(obs, dtype=np.float32), -10.0, 10.0)

    def _potential(self) -> float:
        """Potential-based shaping term (higher = closer to a good landing)."""
        r, c = self.cfg.reward, self.cfg
        x, _, vx, vy, th, om, _ = self.physics.state
        v_safe = 0.6 * c.max_land_vy + sqrt(2.0 * r.brake_decel * self._altitude())
        # Only *too fast* a descent and any upward motion are penalised; being slow is not
        # (fuel cost + altitude term already discourage stalling), which avoids reward exploits.
        too_fast = max(0.0, -vy - v_safe)
        return -(r.w_x * abs(x) / _X_SCALE + r.w_vx * abs(vx) / 20.0 + r.w_angle * abs(th)
                 + r.w_omega * abs(om) + r.w_vy * too_fast / 30.0 + r.w_up * max(0.0, vy) / 30.0
                 + r.w_h * self._altitude() / _Y_SCALE)

    def _touchdown(self) -> dict[str, Any]:
        """Evaluate the touchdown against the success criteria."""
        c, p = self.cfg, self.physics
        x, _, vx, vy, th, om, fuel = p.state
        (lx, _), (rx, _) = p.feet()
        half_pad = c.pad_width / 2.0
        checks = {
            "off_pad": max(abs(lx), abs(rx)) > half_pad,
            "vertical_speed": abs(vy) > c.max_land_vy,
            "horizontal_speed": abs(vx) > c.max_land_vx,
            "tilt": abs(th) > c.max_land_tilt,
            "spin": abs(om) > c.max_land_omega,
        }
        return {
            "success": not any(checks.values()),
            "failed_checks": [k for k, bad in checks.items() if bad],
            "vy": float(vy), "vx": float(vx), "speed": float(p.speed()),
            "tilt": float(th), "omega": float(om), "x_error": float(x),
            "fuel_used": float(self.fuel_used), "fuel_left": float(fuel),
            "time": float(p.time),
        }

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c, u = self.cfg, self.np_random.uniform
        self.physics.reset(u(*c.init_x), u(*c.init_y), u(*c.init_vx), u(*c.init_vy),
                           u(*c.init_theta), u(*c.init_omega))
        self.steps, self.fuel_used, self.outcome = 0, 0.0, None
        self.last_action = np.zeros(2, dtype=np.float32)
        self.trail.clear()
        self.trail.append((self.physics.state[0], self.physics.state[1]))
        self._prev_potential = self._potential()
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        if not np.all(np.isfinite(action)):
            raise ValueError(f"Non-finite action: {action}")
        self.last_action = action.astype(np.float32)
        c, p = self.cfg, self.physics
        throttle = max(0.0, action[0])
        gimbal = action[1] * c.physics.max_gimbal

        fuel_before = p.fuel
        for _ in range(c.action_repeat):
            p.step(throttle, gimbal, c.dt)
            if p.in_contact():
                break
        step_fuel = fuel_before - p.fuel
        self.fuel_used += step_fuel
        self.steps += 1
        self.trail.append((p.state[0], p.state[1]))

        # Shaping reward and fuel cost
        potential = self._potential()
        reward = potential - self._prev_potential
        self._prev_potential = potential
        reward -= c.reward.fuel_cost * step_fuel / c.physics.fuel_mass

        terminated = truncated = False
        info: dict[str, Any] = {}
        if p.in_contact():
            terminated = True
            landing = self._touchdown()
            info["landing"] = landing
            if landing["success"]:
                self.outcome = "success"
                reward += c.reward.success_reward + c.reward.fuel_bonus * landing["fuel_left"] / c.physics.fuel_mass
            else:
                self.outcome = "crash"
                reward += c.reward.crash_penalty
        elif abs(p.state[0]) > c.max_abs_x or p.state[1] > c.max_altitude:
            terminated, self.outcome = True, "out_of_bounds"
            reward += c.reward.crash_penalty
        elif self.steps >= c.max_steps:
            truncated, self.outcome = True, "timeout"

        if terminated or truncated:
            info["outcome"] = self.outcome
            info["fuel_used"] = self.fuel_used
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward * c.reward.scale), terminated, truncated, info

    # --------------------------------------------------------------- rendering
    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .render import Renderer  # lazy: training never imports pygame
            self._renderer = Renderer(self.cfg, headless=self.render_mode == "rgb_array")
        return self._renderer.draw(self, human=self.render_mode == "human")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
