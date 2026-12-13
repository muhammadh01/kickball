"""Physics checks: the simulation should agree with real numbers and simple theory."""

import numpy as np
import pytest

from kickball import Ball, Turf, drop_test, kick, probe, roll_test
from kickball.env import KickEnv
from kickball.sim import expected_roll_deceleration


def test_full_ball_passes_fifa_drop_test():
    # FIFA Quality Pro: dropped from 2 m onto steel, the rebound must be 1.35-1.55 m.
    assert 1.35 <= drop_test(pressure=1.0) <= 1.55


def test_soft_ball_bounces_lower():
    assert drop_test(pressure=0.0) < drop_test(pressure=1.0)


@pytest.mark.parametrize("rolling", [0.010, 0.020, 0.030])
def test_rolling_deceleration_close_to_theory(rolling):
    # Within 10%: in MuJoCo, sliding and rolling friction share one friction cone,
    # which makes rolling resistance slightly weaker than the textbook formula.
    turf = Turf(rolling=rolling)
    assert roll_test(turf) == pytest.approx(expected_roll_deceleration(turf), rel=0.10)


@pytest.mark.parametrize("pressure, contact_ms", [(1.0, 8.0), (0.0, 14.0)])
def test_tap_contact_time_matches_pressure(pressure, contact_ms):
    taps = probe(Ball(pressure=pressure), Turf())
    assert taps["contact_time"] * 1000 == pytest.approx(contact_ms, abs=1.0)


def test_faster_swing_kicks_further():
    assert kick(Ball(), Turf(), hip_speed=5.0).distance > kick(Ball(), Turf(), hip_speed=3.0).distance


def test_heavier_ball_stops_sooner():
    assert kick(Ball(mass=0.45), Turf(), 4.0).distance < kick(Ball(mass=0.41), Turf(), 4.0).distance


def test_softer_ball_stops_sooner():
    assert kick(Ball(pressure=0.0), Turf(), 4.0).distance < kick(Ball(pressure=1.0), Turf(), 4.0).distance


def test_more_rolling_resistance_stops_sooner():
    assert kick(Ball(), Turf(rolling=0.03), 4.0).distance < kick(Ball(), Turf(rolling=0.01), 4.0).distance


@pytest.mark.parametrize("mode", ["blind", "oracle"])
def test_env_runs_one_episode(mode):
    env = KickEnv(mode)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    _, reward, terminated, _, info = env.step(np.array([0.0], dtype=np.float32))
    assert terminated and reward <= 0 and np.isfinite(info["distance"])
