import numpy as np
from kawm.planning.reward import make_reward, replay_steps


def test_replay_stages_and_done():
    kp = np.stack([np.arange(21.0), np.zeros(21)], 1)[:, None, :]      # one keypoint moving along x, 21 frames
    goals = np.array([[[10.0, 0.0]], [[20.0, 0.0]]])
    out = replay_steps(kp, goals, lambda l: 0.0, theta=2.0, stage_bonus=1.0, final_bonus=5.0)
    assert len(out["stage"]) == 18
    assert out["stage"][:8] == [0] * 8 and out["stage"][8:] == [1] * 10
    assert out["done"][-1] and not any(out["done"][:-1])
    assert out["reward"][7] == 1.0 and out["reward"][17] == 6.0


def test_dense_reward_monotone():
    r = make_reward(50.0)
    xs = np.linspace(0, 60, 61)
    ys = np.array([r(x) for x in xs])
    assert ys[0] == 1.0 and ys[-1] == 0.0 and (np.diff(ys) <= 1e-12).all()
