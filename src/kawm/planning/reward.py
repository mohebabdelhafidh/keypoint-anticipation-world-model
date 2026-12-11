"""ReLAM-style reward (paper Eq. 3-5) with my constants; the paper gives the form, not these numbers.

l       = mean over keypoints of the L2 distance (px, 128px images) to the current subgoal      (Eq. 3)
r_dense = piecewise-linear, decreasing in l, steeper near the target                              (Eq. 5)
r       = r_dense + stage_bonus when l <= theta (the next subgoal then becomes the target;
          one stage advance per frame) + final_bonus when the last stage completes (episode ends)  (Eq. 4)
"""
import numpy as np


def make_reward(lmax=50.0):
    L = np.array([0, .07, .17, .33, .67, 1.0]) * lmax
    B = np.array([1.0, .8, .55, .3, .1, 0.0])
    return lambda l: float(np.interp(l, L, B))


def replay_steps(kp, goals, r_dense, theta, stage_bonus, final_bonus):
    """kp (T,K,2) keypoints per frame; goals (J,K,2). One entry per transition t -> t+1, stopping when the
    last stage completes. Returns dict of lists: stage (target stage at frame t), reward, done, next_stage, dist.
    Equivalent to the replay in scripts/14_reward_check.py (reward of transition t uses frame t+1)."""
    T, J = len(kp), len(goals)
    s = 0
    out = {"stage": [], "reward": [], "done": [], "next_stage": [], "dist": []}
    for t in range(T - 1):
        l = float(np.linalg.norm(kp[t + 1] - goals[s], axis=-1).mean())
        r = r_dense(l)
        ns, d = s, False
        if l <= theta:
            r += stage_bonus
            ns = s + 1
            if ns == J:
                r += final_bonus
                d = True
        out["stage"].append(s)
        out["reward"].append(r)
        out["done"].append(d)
        out["next_stage"].append(ns)
        out["dist"].append(l)
        s = ns
        if d:
            break
    return out
