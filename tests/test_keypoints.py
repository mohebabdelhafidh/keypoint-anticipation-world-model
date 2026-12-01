import numpy as np
from kawm.keypoints.keyframes import select_keyframes
from kawm.keypoints.select import farthest_point_sampling, select_keypoints


def test_keyframe_finds_corner():
    # L-shaped path: right for 10 steps, then down for 10 steps -> corner at t=10
    a = np.stack([np.arange(11), np.zeros(11)], 1).astype(float)
    b = np.stack([np.full(10, 10.0), np.arange(1, 11)], 1)
    kp = np.concatenate([a, b])[:, None, :]  # (21,1,2)
    keys = select_keyframes(kp, m=3, M=15, smooth=1)
    assert keys[0] == 0 and keys[-1] == 20 and 10 in keys


def test_fps_spreads():
    pts = np.array([[0, 0], [1, 0], [10, 0], [11, 0]], float)
    assert set(farthest_point_sampling(pts, 2, start=0)) == {0, 3}


def test_select_drops_static_points():
    T = 10
    moving = np.stack([np.arange(T) * 3.0, np.zeros(T)], 1)
    static = np.tile([[50.0, 50.0]], (T, 1))
    tracks = np.stack([moving, static], 1)
    idx, _ = select_keypoints(tracks, np.ones((T, 2)), k=2, theta_px=6.0)
    assert list(idx) == [0]
