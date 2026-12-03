"""Environment API, determinism and termination-logic tests."""
import dataclasses

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rocket_lander.config import EnvConfig, load_config
from rocket_lander.env import RocketLandingEnv


def place(env: RocketLandingEnv, base_alt=1.0, x=0.0, vx=0.0, vy=-1.0, theta=0.0, omega=0.0):
    """Put the rocket at a chosen state just above the ground."""
    env.reset(seed=0)
    h = env.cfg.physics.height
    env.physics.reset(x, h / 2 + base_alt, vx, vy, theta, omega)
    env._prev_potential = env._potential()


def test_gymnasium_api_compliance():
    check_env(RocketLandingEnv(), skip_render_check=True)


def test_reset_is_deterministic_for_a_seed():
    a, b = RocketLandingEnv(), RocketLandingEnv()
    oa, _ = a.reset(seed=123)
    ob, _ = b.reset(seed=123)
    assert np.array_equal(oa, ob)
    action = np.array([0.3, -0.2], dtype=np.float32)
    for _ in range(20):
        ra = a.step(action)
        rb = b.step(action)
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]


def test_initial_state_within_configured_ranges():
    env = RocketLandingEnv()
    for seed in range(20):
        env.reset(seed=seed)
        x, y, vx, vy, th, om, fuel = env.physics.state
        c = env.cfg
        assert c.init_x[0] <= x <= c.init_x[1] and c.init_y[0] <= y <= c.init_y[1]
        assert c.init_vy[0] <= vy <= c.init_vy[1] and fuel == c.physics.fuel_mass


def test_gentle_centred_touchdown_is_success():
    env = RocketLandingEnv()
    place(env, base_alt=0.05, vy=-1.5)
    _, reward, terminated, _, info = env.step(np.array([-1.0, 0.0]))  # engine off
    assert terminated and info["outcome"] == "success" and reward > 5
    assert info["landing"]["failed_checks"] == []


@pytest.mark.parametrize("kwargs,check", [
    (dict(vy=-12.0), "vertical_speed"),
    (dict(vx=5.0, vy=-1.0), "horizontal_speed"),
    (dict(theta=0.3, vy=-1.0), "tilt"),
    (dict(x=60.0, vy=-1.0), "off_pad"),
    (dict(omega=0.5, vy=-1.0), "spin"),
])
def test_bad_touchdowns_fail_for_the_right_reason(kwargs, check):
    env = RocketLandingEnv()
    place(env, base_alt=0.02, **kwargs)
    _, reward, terminated, _, info = env.step(np.array([-1.0, 0.0]))
    assert terminated and info["outcome"] == "crash" and reward < -5
    assert check in info["landing"]["failed_checks"]


def test_out_of_bounds_and_timeout():
    env = RocketLandingEnv()
    place(env, base_alt=100.0, x=env.cfg.max_abs_x + 1, vy=0.0)
    _, reward, terminated, _, info = env.step(np.array([-1.0, 0.0]))
    assert terminated and info["outcome"] == "out_of_bounds" and reward < -5

    cfg = dataclasses.replace(EnvConfig(), max_steps=3)
    env = RocketLandingEnv(cfg)
    env.reset(seed=1)
    hover = np.array([0.0, 0.0])
    results = [env.step(hover) for _ in range(3)]
    assert results[-1][3] is True and results[-1][4]["outcome"] == "timeout"


def test_fuel_accounting_and_observation_bounds():
    env = RocketLandingEnv()
    obs, _ = env.reset(seed=5)
    assert env.observation_space.contains(obs)
    total = 0.0
    for _ in range(10):
        obs, *_ = env.step(np.array([1.0, 0.0]))  # full throttle
        assert env.observation_space.contains(obs)
    expected = env.cfg.physics.max_thrust / (env.cfg.physics.isp * 9.80665) * 10 * env.cfg.dt * env.cfg.action_repeat
    assert env.fuel_used == pytest.approx(expected, rel=1e-6)
    assert obs[6] == pytest.approx(1 - env.fuel_used / env.cfg.physics.fuel_mass)


def test_config_overrides_and_validation(tmp_path):
    f = tmp_path / "c.json"
    f.write_text('{"env": {"physics": {"fuel_mass": 1234}, "init_x": [-5, 5]}, "train": {"n_envs": 2}}')
    env_cfg, train_cfg = load_config(f)
    assert env_cfg.physics.fuel_mass == 1234 and env_cfg.init_x == (-5, 5) and train_cfg.n_envs == 2
    f.write_text('{"env": {"bogus": 1}}')
    with pytest.raises(KeyError):
        load_config(f)
    with pytest.raises(ValueError):
        load_config(tmp_path / "missing.json")
