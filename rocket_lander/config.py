"""Configuration dataclasses for the simulator, reward function and PPO training.

Every tunable number lives here. Defaults describe a Falcon-9-class first stage
performing a single-engine landing burn. Any value can be overridden from a JSON
file (see ``configs/default.json``) via :func:`load_config`.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

G0 = 9.80665  # standard gravity [m/s^2], used for the Isp <-> exhaust-velocity relation


@dataclass
class PhysicsConfig:
    """Rocket and environment physical parameters (SI units)."""

    gravity: float = 9.81  # local gravitational acceleration [m/s^2]
    height: float = 40.0  # vehicle length [m]
    leg_span: float = 10.0  # distance between landing feet [m]
    dry_mass: float = 22_000.0  # structure + engine + legs [kg]
    fuel_mass: float = 3_000.0  # propellant available for the landing burn [kg]
    max_thrust: float = 600_000.0  # engine thrust at throttle=1 [N]
    isp: float = 282.0  # specific impulse [s]
    max_gimbal: float = 0.14  # engine gimbal limit [rad] (~8 deg)
    # Atmosphere (exponential model) and aerodynamic drag
    rho0: float = 1.225  # sea-level air density [kg/m^3]
    scale_height: float = 8_500.0  # atmospheric scale height [m]
    cda_axial: float = 8.6  # Cd*A flowing along the body axis [m^2]
    cda_lateral: float = 180.0  # Cd*A flowing across the body [m^2]

    @property
    def engine_arm(self) -> float:
        """Distance from centre of mass to the engine gimbal point [m] (COM at mid-height)."""
        return self.height / 2.0


@dataclass
class RewardConfig:
    """Potential-based shaping weights plus terminal rewards.

    Shaping reward = potential(s') - potential(s), so it does not change which policy
    is optimal; it only makes the learning signal denser.
    """

    w_x: float = 50.0  # horizontal offset from pad centre (per 100 m)
    w_vx: float = 25.0  # horizontal speed (per 20 m/s)
    w_angle: float = 30.0  # tilt from vertical (per rad)
    w_omega: float = 10.0  # angular rate (per rad/s)
    w_vy: float = 40.0  # descent speed in excess of the safe braking profile (per 30 m/s)
    w_up: float = 40.0  # upward velocity (per 30 m/s); climbing back up wastes fuel
    w_h: float = 20.0  # altitude (per 500 m); makes hovering unattractive
    brake_decel: float = 10.0  # deceleration assumed by the safe descent profile [m/s^2]
    fuel_cost: float = 100.0  # penalty for burning the whole tank
    success_reward: float = 100.0
    fuel_bonus: float = 20.0  # extra reward for landing with a full tank (scaled by fuel left)
    crash_penalty: float = -100.0
    scale: float = 0.1  # global multiplier on the per-step reward (keeps value targets ~O(10))


@dataclass
class EnvConfig:
    """Environment, episode and success-criteria settings."""

    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dt: float = 0.02  # physics integration step [s]
    action_repeat: int = 5  # physics steps per agent decision (control period = 0.1 s)
    max_steps: int = 400  # agent steps before truncation
    pad_width: float = 40.0  # landing platform width [m]; both feet must be on it
    max_abs_x: float = 400.0  # horizontal limit; leaving it ends the episode
    max_altitude: float = 900.0  # ceiling; exceeding it ends the episode
    # Initial-state distribution (uniform in [low, high]); y is centre-of-mass altitude
    init_x: tuple[float, float] = (-100.0, 100.0)
    init_y: tuple[float, float] = (400.0, 600.0)
    init_vx: tuple[float, float] = (-15.0, 15.0)
    init_vy: tuple[float, float] = (-70.0, -30.0)
    init_theta: tuple[float, float] = (-0.1, 0.1)
    init_omega: tuple[float, float] = (-0.02, 0.02)
    # Touchdown is a success only if every limit below is respected
    max_land_vy: float = 3.0  # [m/s]
    max_land_vx: float = 2.0  # [m/s]
    max_land_tilt: float = 0.1  # [rad]
    max_land_omega: float = 0.2  # [rad/s]


@dataclass
class TrainConfig:
    """PPO hyper-parameters and training-run settings."""

    total_timesteps: int = 2_000_000
    n_envs: int = 8
    seed: int = 0
    learning_rate: float = 1e-4
    n_steps: int = 512  # rollout length per environment
    batch_size: int = 512
    n_epochs: int = 10
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    target_kl: float = 0.02  # stop a PPO epoch early if the policy moves too far (<= 0 disables)
    net_arch: tuple[int, ...] = (128, 128)
    log_std_init: float = -1.0  # initial action noise std = exp(-1) ~ 0.37 (SB3 default 0 is too noisy here)
    eval_freq: int = 50_000  # in total environment steps
    n_eval_episodes: int = 30
    device: str = "cpu"  # small MLPs train faster on CPU
    log_dir: str = "runs"


def _update(obj: Any, values: dict[str, Any], path: str = "") -> None:
    """Recursively apply ``values`` onto a dataclass instance, rejecting unknown keys."""
    names = {f.name for f in dataclasses.fields(obj)}
    for key, val in values.items():
        if key not in names:
            raise KeyError(f"Unknown config key '{path}{key}'. Valid keys: {sorted(names)}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(val, dict):
                raise TypeError(f"'{path}{key}' must be an object")
            _update(current, val, f"{path}{key}.")
        elif isinstance(current, tuple):
            setattr(obj, key, tuple(val))
        else:
            setattr(obj, key, type(current)(val))


def load_config(path: str | Path | None = None) -> tuple[EnvConfig, TrainConfig]:
    """Return ``(EnvConfig, TrainConfig)``; overrides are read from a JSON file if given.

    The JSON may contain ``"env"`` and/or ``"train"`` objects mirroring the dataclasses.
    """
    env_cfg, train_cfg = EnvConfig(), TrainConfig()
    if path is not None:
        p = Path(path)
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read config file '{p}': {exc}") from exc
        unknown = set(data) - {"env", "train"}
        if unknown:
            raise KeyError(f"Unknown top-level config sections: {sorted(unknown)}")
        _update(env_cfg, data.get("env", {}), "env.")
        _update(train_cfg, data.get("train", {}), "train.")
    return env_cfg, train_cfg


def dump_config(env_cfg: EnvConfig, train_cfg: TrainConfig) -> dict[str, Any]:
    """Serialise both configs to a JSON-compatible dict (stored next to every trained model)."""
    return {"env": dataclasses.asdict(env_cfg), "train": dataclasses.asdict(train_cfg)}
