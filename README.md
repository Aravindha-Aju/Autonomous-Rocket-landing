# Autonomous Rocket Landing Simulator (PPO)

A custom 2D rocket-physics simulator, a Gymnasium environment, a PPO agent
(Stable-Baselines3 + PyTorch) that **learns** to perform a controlled vertical landing,
and a Pygame visualiser with a live telemetry HUD. No landing behaviour is hard-coded:
the policy is a neural network trained purely from the reward signal.

![frame](docs/landing_frame.png)

## Project layout

```
rocket_lander/
  config.py    dataclass configs (physics, reward, env, PPO) + JSON overrides
  physics.py   RK4 rigid-body rocket model (gravity, thrust, gimbal torque, fuel, drag)
  env.py       Gymnasium environment, reward shaping, landing criteria
  metrics.py   fixed-seed roll-outs and metric summaries
  render.py    Pygame renderer (lazy-imported; training needs no display)
train.py       PPO training (resumable, best-checkpoint selection)
evaluate.py    metrics, live rendering, snapshots, random baseline
configs/       default.json, stage1_land.json, stage2_fuel.json
tests/         23 tests: physics vs. closed-form solutions, env logic
pretrained/    best_model.zip + its config + 200-episode evaluation results
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # 23 tests should pass
```
Python 3.10+. Training runs on CPU (small MLP); a GPU is not needed.

## Run

```bash
# Watch the pretrained agent land (Pygame window; Esc closes it)
python evaluate.py pretrained/best_model.zip --render --episodes 5

# Metrics over 200 unseen scenarios (+ per-episode CSV and summary JSON)
python evaluate.py pretrained/best_model.zip --episodes 200 --out results/eval

# Untrained random-action baseline
python evaluate.py --policy random --episodes 100

# Save a PNG of one landing without opening a window
python evaluate.py pretrained/best_model.zip --snapshot frame.png --episodes 1
```

## Training

See "Known limitations" first: training is sensitive. The procedure below is the two-stage
curriculum that produced the shipped model: first learn to land with a light fuel penalty,
then tighten the fuel penalty. Each command is resumable, so long runs can be split.

```bash
# Stage 1: learn to land (fuel penalty 20)
python train.py --config configs/stage1_land.json --timesteps 1500000 --name run1

# Stage 2: continue from stage 1 with a strong fuel penalty (100)
python train.py --config configs/stage2_fuel.json --timesteps 1000000 --name run1 \
                --resume runs/run1/final_model.zip

python evaluate.py runs/run1/best_model.zip --episodes 200
```
Every `--eval_freq` steps the agent is judged deterministically on 30 fixed scenarios and the
best checkpoint (by success rate, then return) is stored as `best_model.zip`. **Use
`best_model.zip`, not `final_model.zip`**: later checkpoints can regress (see below).
`python train.py --help` lists options; any simulator or PPO value can be overridden in a
JSON file (see `configs/default.json` for every key).

## Model summary

**Physics** (`physics.py`, SI units, RK4, dt = 0.02 s): constant gravity; thrust
`T = throttle * Tmax` along the body axis deflected by the gimbal angle; torque from the
engine offset `arm = L/2`; propellant flow `mdot = T / (Isp * g0)` so mass and inertia
(`I = m L^2 / 12`) change during the burn; quadratic drag with exponential atmosphere and an
angle-dependent drag area. Defaults: 22 t dry mass, 3 t propellant, 600 kN, Isp 282 s, 40 m tall.
Not modelled: aerodynamic torque, COM shift, thrust vs. ambient pressure, ground contact
dynamics (touchdown ends the episode). The test-suite verifies free fall, the Tsiolkovsky
equation, terminal velocity, hover throttle, torque sign and energy conservation.

**Agent interface.** Observation (8): x, base altitude, vx, vy, tilt, angular rate, fuel
fraction, applied throttle (fixed scales). Action (2, continuous): throttle `clip(a,0,1)`
and gimbal angle. Control period 0.1 s.

**Reward**: potential-based shaping (offset, speeds, tilt, spin, excess descent speed over
a braking profile, upward motion, altitude), a fuel penalty, +100 (+ fuel bonus) for a
successful landing and -100 for a crash or leaving the volume, all scaled by 0.1.

**Success** requires touching down with both feet on the 40 m pad, |vy| <= 3 m/s,
|vx| <= 2 m/s, tilt <= 0.1 rad and spin <= 0.2 rad/s.

## Results (pretrained model, 200 unseen episodes, seeds 50000-50199)

| Metric | PPO agent | Random actions |
|---|---|---|
| Landing success rate | **92.0 %** (184/200) | 0 % |
| Fuel consumed | 2348 ± 168 kg (78 % of tank) | ~525 kg (crashes early) |
| Touchdown vertical speed | 1.04 ± 0.39 m/s | 52 ± 11 m/s |
| Touchdown total speed | 1.68 ± 0.39 m/s | 54 ± 10 m/s |
| Offset from pad centre | 6.1 ± 3.3 m | 70 ± 56 m |
| Flight time | 24.5 ± 1.9 s | 9.7 s |

Scenario seeds are disjoint from those used to pick the checkpoint (10000+). Raw data:
`pretrained/eval_200_episodes*.{csv,json}`. Re-run `evaluate.py` to reproduce them exactly
(evaluation is deterministic for a given model and seed).

## Known limitations (please read)

* **Fuel efficiency is poor.** The agent descends slowly on a long, gentle burn instead of an
  efficient suicide burn, consuming ~78 % of the tank. Success rate is the strength of this
  agent; fuel economy is not.
* **Training is unstable.** Success rate oscillates and can collapse to 0 % even late in
  training, which is why checkpoint selection matters. I did not find hyper-parameters that
  make PPO converge smoothly.
* **Reproducibility.** The shipped model was produced by chained, resumed runs whose settings
  changed between chunks (learning rate and fuel penalty); `stage1_land.json` /
  `stage2_fuel.json` approximate that recipe but I did **not** re-run the full pipeline end to
  end from scratch to confirm it reaches the same score. Resumed chunks also re-seed the
  environments, so runs are not bit-identical to an uninterrupted one. Evaluation of a given
  checkpoint is fully reproducible.
* Training from scratch with a high fuel penalty (the `default.json` values) learns slowly;
  use the staged configs.
* Single scenario family (vertical landing from 400-600 m, no wind or engine failures).
