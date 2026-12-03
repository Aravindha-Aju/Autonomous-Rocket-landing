#!/usr/bin/env python
"""Train a PPO agent to land the rocket.

    python train.py                                   # defaults (1M steps, ~10 min on CPU)
    python train.py --timesteps 2000000 --seed 1 --name run2
    python train.py --config configs/default.json
    python train.py --resume runs/ppo_seed0/final_model.zip --timesteps 500000

Outputs in ``runs/<name>/``: ``best_model.zip`` (best success rate on a fixed evaluation
set), ``final_model.zip``, ``config.json`` and ``progress.csv`` / ``eval_log.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_lander.config import EnvConfig, TrainConfig, dump_config, load_config
from rocket_lander.env import RocketLandingEnv
from rocket_lander.metrics import run_episodes, summarize

EVAL_SEED = 10_000  # fixed seeds -> every checkpoint is judged on identical scenarios


class EvalCallback(BaseCallback):
    """Periodically evaluate deterministically; keep the checkpoint with the best success rate."""

    def __init__(self, env_cfg: EnvConfig, train_cfg: TrainConfig, run_dir: Path) -> None:
        super().__init__()
        self.env_cfg, self.train_cfg, self.run_dir = env_cfg, train_cfg, run_dir
        self.env = RocketLandingEnv(env_cfg)
        self.next_eval = train_cfg.eval_freq
        self.best_file = run_dir / "best_score.json"
        self.best = tuple(json.loads(self.best_file.read_text())) if self.best_file.exists() else (-1.0, -1e9)
        self.t0 = time.time()
        self.log_file = run_dir / "eval_log.csv"

    def _evaluate(self) -> None:
        policy = lambda obs: self.model.predict(obs, deterministic=True)[0]  # noqa: E731
        recs = run_episodes(policy, self.env_cfg, self.train_cfg.n_eval_episodes, EVAL_SEED, env=self.env)
        s = summarize(recs, self.env_cfg.physics.fuel_mass)
        score = (s["success_rate"], s["episode_return"]["mean"])
        new_file = not self.log_file.exists()
        with self.log_file.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["timesteps", "success_rate", "mean_return", "fuel_used_kg", "landing_speed_ms"])
            w.writerow([self.num_timesteps, s["success_rate"], score[1], s["fuel_used_kg"]["mean"],
                        s["landing_speed_ms"]["mean"]])
        star = ""
        if score > self.best:
            self.best = score
            self.model.save(self.run_dir / "best_model")
            self.best_file.write_text(json.dumps(score))
            star = " *best*"
        for k, v in (("eval/success_rate", score[0]), ("eval/mean_return", score[1])):
            self.logger.record(k, v)
        print(f"[{self.num_timesteps:>9,} steps | {time.time() - self.t0:6.0f}s] eval success "
              f"{100 * score[0]:5.1f}% | return {score[1]:8.1f} | fuel {s['fuel_used_kg']['mean']:6.0f} kg | "
              f"touchdown {s['landing_speed_ms']['mean']:5.2f} m/s{star}", flush=True)

    def _on_training_start(self) -> None:
        # When resuming, num_timesteps starts at the loaded value: align the next evaluation to it.
        freq = self.train_cfg.eval_freq
        self.next_eval = (self.num_timesteps // freq + 1) * freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.train_cfg.eval_freq
        return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON file overriding env/train defaults")
    p.add_argument("--timesteps", type=int, help="environment steps to train for in this run")
    p.add_argument("--seed", type=int)
    p.add_argument("--n-envs", type=int)
    p.add_argument("--name", help="run directory name under log_dir (default: ppo_seed<seed>)")
    p.add_argument("--resume", help="path to a saved model.zip to continue training")
    p.add_argument("--subproc", action="store_true", help="use one process per env (multi-core machines)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        env_cfg, train_cfg = load_config(args.config)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    for field, value in (("total_timesteps", args.timesteps), ("seed", args.seed), ("n_envs", args.n_envs)):
        if value is not None:
            setattr(train_cfg, field, value)

    run_dir = Path(train_cfg.log_dir) / (args.name or f"ppo_seed{train_cfg.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(dump_config(env_cfg, train_cfg), indent=2))

    set_random_seed(train_cfg.seed)
    torch.set_num_threads(1)  # tiny MLPs: threading overhead outweighs any gain
    venv = make_vec_env(RocketLandingEnv, n_envs=train_cfg.n_envs, seed=train_cfg.seed,
                        env_kwargs={"config": env_cfg},
                        vec_env_cls=SubprocVecEnv if args.subproc else DummyVecEnv)

    if args.resume:
        try:
            lr = train_cfg.learning_rate  # the config value overrides the saved one when resuming
            model = PPO.load(args.resume, env=venv, device=train_cfg.device,
                             custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr})
        except (OSError, ValueError) as exc:
            print(f"Cannot load '{args.resume}': {exc}", file=sys.stderr)
            return 2
    else:
        model = PPO(
            "MlpPolicy", venv, seed=train_cfg.seed, device=train_cfg.device, verbose=0,
            learning_rate=train_cfg.learning_rate, n_steps=train_cfg.n_steps,
            batch_size=train_cfg.batch_size, n_epochs=train_cfg.n_epochs, gamma=train_cfg.gamma,
            gae_lambda=train_cfg.gae_lambda, clip_range=train_cfg.clip_range, ent_coef=train_cfg.ent_coef,
            target_kl=train_cfg.target_kl if train_cfg.target_kl > 0 else None,
            policy_kwargs={"net_arch": {"pi": list(train_cfg.net_arch), "vf": list(train_cfg.net_arch)},
                           "log_std_init": train_cfg.log_std_init},
        )
    model.set_logger(configure(str(run_dir), ["csv"]))

    print(f"Training '{run_dir.name}': {train_cfg.total_timesteps:,} steps, {train_cfg.n_envs} envs, "
          f"seed {train_cfg.seed}, device {train_cfg.device}", flush=True)
    try:
        model.learn(total_timesteps=train_cfg.total_timesteps, reset_num_timesteps=not args.resume,
                    callback=EvalCallback(env_cfg, train_cfg, run_dir))
    except KeyboardInterrupt:
        print("Interrupted - saving current model.", flush=True)
    finally:
        model.save(run_dir / "final_model")
        venv.close()
    print(f"Saved models to {run_dir}/ (best_model.zip, final_model.zip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
