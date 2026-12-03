#!/usr/bin/env python
"""Evaluate a trained agent (or a random baseline) and report landing metrics.

    python evaluate.py runs/ppo_seed0/best_model.zip                 # 100 episodes
    python evaluate.py runs/ppo_seed0/best_model.zip --render        # watch it in Pygame
    python evaluate.py --policy random                               # untrained baseline
    python evaluate.py MODEL --snapshot out.png                      # save a frame of one landing

The environment configuration used for training is read from ``config.json`` next to the
model, so evaluation always matches training unless ``--config`` is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from rocket_lander.config import EnvConfig, load_config
from rocket_lander.env import RocketLandingEnv
from rocket_lander.metrics import format_summary, run_episodes, summarize


def env_config_for(model_path: Path | None, config: str | None) -> EnvConfig:
    if config:
        return load_config(config)[0]
    if model_path is not None and (model_path.parent / "config.json").exists():
        tmp = model_path.parent / "config.json"
        env_cfg = EnvConfig()
        from rocket_lander.config import _update  # reuse the validated JSON merge
        _update(env_cfg, json.loads(tmp.read_text()).get("env", {}), "env.")
        return env_cfg
    return EnvConfig()


def save_snapshot(policy, env_cfg: EnvConfig, seed: int, path: str) -> None:
    """Fly one episode off-screen and save a PNG of the final frame."""
    env = RocketLandingEnv(env_cfg, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, te, tr, _ = env.step(policy(obs))
        done = te or tr
        env.render()
    env._renderer.pg.image.save(env._renderer.screen, path)
    env.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="path to a PPO .zip model")
    p.add_argument("--policy", choices=["ppo", "random"], default="ppo")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=50_000, help="first episode seed (training evals use 10000+)")
    p.add_argument("--config", help="JSON config (default: config.json beside the model)")
    p.add_argument("--render", action="store_true", help="show the Pygame window")
    p.add_argument("--snapshot", help="save a PNG of the final frame of the first episode")
    p.add_argument("--out", help="write per-episode CSV and summary JSON with this path prefix")
    args = p.parse_args()

    model_path = Path(args.model) if args.model else None
    if args.policy == "ppo" and model_path is None:
        p.error("a model path is required unless --policy random")
    try:
        env_cfg = env_config_for(model_path, args.config)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    if args.policy == "random":
        rng = np.random.default_rng(0)
        policy = lambda obs: rng.uniform(-1, 1, 2)  # noqa: E731
    else:
        from stable_baselines3 import PPO
        try:
            model = PPO.load(model_path, device="cpu")
        except (OSError, ValueError) as exc:
            print(f"Cannot load model '{model_path}': {exc}", file=sys.stderr)
            return 2
        policy = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731

    if args.snapshot:
        save_snapshot(policy, env_cfg, args.seed, args.snapshot)
        print(f"Saved {args.snapshot}")
    try:
        records = run_episodes(policy, env_cfg, args.episodes, args.seed, render=args.render)
    except KeyboardInterrupt:
        print("Stopped.")
        return 0
    summary = summarize(records, env_cfg.physics.fuel_mass)
    print(format_summary(summary))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{args.out}_episodes.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        Path(f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Wrote {args.out}_episodes.csv and {args.out}_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
