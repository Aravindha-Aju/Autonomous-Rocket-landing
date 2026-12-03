"""Episode roll-outs and the performance metrics reported by training and evaluation."""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

from .config import EnvConfig
from .env import RocketLandingEnv

Policy = Callable[[np.ndarray], np.ndarray]


def run_episodes(policy: Policy, env_cfg: EnvConfig, n_episodes: int, seed: int,
                 env: RocketLandingEnv | None = None, render: bool = False) -> list[dict]:
    """Run ``n_episodes`` with fixed seeds ``seed + i`` and return one record per episode.

    Fixed seeds mean two policies (or two checkpoints) face identical initial conditions.
    """
    env = env or RocketLandingEnv(env_cfg, render_mode="human" if render else None)
    records = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done, info = 0.0, False, {}
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            total += reward
            done = terminated or truncated
        landing = info.get("landing", {})
        records.append({
            "episode": i, "seed": seed + i, "outcome": info["outcome"],
            "success": info["outcome"] == "success", "return": total,
            "steps": env.steps, "sim_time": env.sim_time, "fuel_used": info["fuel_used"],
            "touchdown": bool(landing),
            "landing_vy": landing.get("vy", np.nan), "landing_vx": landing.get("vx", np.nan),
            "landing_speed": landing.get("speed", np.nan), "landing_tilt": landing.get("tilt", np.nan),
            "x_error": landing.get("x_error", np.nan),
            "failed_checks": ",".join(landing.get("failed_checks", [])),
        })
    return records


def _stat(values) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def summarize(records: list[dict], fuel_capacity: float) -> dict:
    """Aggregate per-episode records into the headline metrics."""
    n = len(records)
    if n == 0:
        raise ValueError("No episode records to summarise")
    ok = [r for r in records if r["success"]]
    touched = [r for r in records if r["touchdown"]]
    fuel_used = _stat([r["fuel_used"] for r in records])
    return {
        "episodes": n,
        "success_rate": len(ok) / n,
        "outcomes": dict(Counter(r["outcome"] for r in records)),
        "fuel_used_kg": fuel_used,
        "fuel_used_pct_of_tank": {k: 100 * v / fuel_capacity for k, v in fuel_used.items()},
        "fuel_used_successful_kg": _stat([r["fuel_used"] for r in ok]),
        "landing_vertical_speed_ms": _stat([abs(r["landing_vy"]) for r in touched]),
        "landing_horizontal_speed_ms": _stat([abs(r["landing_vx"]) for r in touched]),
        "landing_speed_ms": _stat([r["landing_speed"] for r in touched]),
        "landing_speed_successful_ms": _stat([r["landing_speed"] for r in ok]),
        "pad_offset_m": _stat([abs(r["x_error"]) for r in touched]),
        "episode_return": _stat([r["return"] for r in records]),
        "flight_time_s": _stat([r["sim_time"] for r in records]),
    }


def format_summary(s: dict) -> str:
    """Human-readable table of :func:`summarize` output."""
    f = lambda d, u="": f"{d['mean']:.2f} ± {d['std']:.2f}{u}"  # noqa: E731
    lines = [
        f"Episodes                  : {s['episodes']}",
        f"Landing success rate      : {100 * s['success_rate']:.1f} %",
        f"Outcomes                  : {s['outcomes']}",
        f"Fuel consumed (all)       : {f(s['fuel_used_kg'], ' kg')}  ({s['fuel_used_pct_of_tank']['mean']:.1f} % of tank)",
        f"Fuel consumed (successes) : {f(s['fuel_used_successful_kg'], ' kg')}",
        f"Touchdown vertical speed  : {f(s['landing_vertical_speed_ms'], ' m/s')}",
        f"Touchdown horizontal speed: {f(s['landing_horizontal_speed_ms'], ' m/s')}",
        f"Touchdown speed (total)   : {f(s['landing_speed_ms'], ' m/s')}  (successes: {f(s['landing_speed_successful_ms'], ' m/s')})",
        f"Offset from pad centre    : {f(s['pad_offset_m'], ' m')}",
        f"Episode return            : {f(s['episode_return'])}",
        f"Flight time               : {f(s['flight_time_s'], ' s')}",
    ]
    return "\n".join(lines)
