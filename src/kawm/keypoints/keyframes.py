"""Keyframe selection (ReLAM Eq. 2).

Between consecutive keyframes motion is assumed ~linear. Within the window
[t_prev+m, t_prev+M] the keyframe is the timestep minimizing the summed cosine
between incoming and outgoing displacement vectors (sharpest collective turn).
Stationary points (displacement < min_disp) count as "no turn" (cos = 1) so
tracker jitter does not drive the choice. The final frame is always the last
keyframe (the goal); frame 0 is returned first (initial configuration P_0).
"""
import numpy as np


def smooth_tracks(kp, win=3):
    if win <= 1:
        return kp
    pad = win // 2
    ext = np.pad(kp, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(kp)
    for i in range(win):
        out += ext[i:i + len(kp)]
    return out / win


def turn_score(kp, t, min_disp=0.5, eps=1e-8):
    a = kp[t] - kp[t - 1]
    b = kp[t + 1] - kp[t]
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / (na * nb + eps)
    cos = np.where((na >= min_disp) & (nb >= min_disp), cos, 1.0)
    return float(cos.sum())


def select_keyframes(kp, m=3, M=12, smooth=3, min_disp=0.5):
    """kp (T,K,2) -> sorted int array [0, t_1, ..., T-1]."""
    T = len(kp)
    assert m >= 1 and M >= m
    s = smooth_tracks(kp, smooth)
    keys = [0]
    t_prev = 0
    while True:
        if T - 1 - t_prev <= M:
            if keys[-1] != T - 1:
                keys.append(T - 1)
            break
        window = range(t_prev + m, t_prev + M + 1)
        t = min(window, key=lambda x: turn_score(s, x, min_disp))
        keys.append(int(t))
        t_prev = t
    return np.array(keys, dtype=np.int64)
