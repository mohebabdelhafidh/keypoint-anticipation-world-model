"""Keypoint selection (ReLAM Eq. 1, SAM-free variant).

Candidates are CoTracker grid points seeded on frame 0. A point is kept if it is
visible often enough, stays inside the image, and its maximum pairwise
displacement over time is >= theta. Farthest Point Sampling (on frame-0
positions) then picks K spatially diverse survivors.
"""
import numpy as np


def motion_filter(tracks, vis, image_size=128, theta_px=6.0, min_vis=0.6, margin=2.0):
    """tracks (T,N,2) px, vis (T,N) in [0,1] or bool. Returns boolean mask (N,)."""
    T, N, _ = tracks.shape
    vis_frac = np.asarray(vis, dtype=np.float32).mean(0)
    inside = ((tracks >= -margin) & (tracks <= image_size - 1 + margin)).all(axis=(0, 2))
    # max_{t,t'} ||p_t - p_t'||  (exact, chunked over points to bound memory)
    max_disp = np.zeros(N, dtype=np.float32)
    for s in range(0, N, 128):
        tr = tracks[:, s:s + 128]
        d = np.linalg.norm(tr[:, None] - tr[None], axis=-1)  # (T,T,n)
        max_disp[s:s + 128] = d.max(axis=(0, 1))
    return (vis_frac >= min_vis) & inside & (max_disp >= theta_px), max_disp


def farthest_point_sampling(points, k, start=None):
    """points (M,2) -> indices (<=k) into points."""
    M = len(points)
    k = min(k, M)
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    idx = [int(start) if start is not None else 0]
    dist = np.linalg.norm(points - points[idx[0]], axis=1)
    for _ in range(k - 1):
        nxt = int(dist.argmax())
        idx.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return np.array(idx, dtype=np.int64)


def select_keypoints(tracks, vis, k=8, **filter_kw):
    """Returns indices (<=k,) into the N tracked points, plus the candidate mask."""
    mask, max_disp = motion_filter(tracks, vis, **filter_kw)
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return cand, mask
    p0 = tracks[0, cand]
    start = int(max_disp[cand].argmax())  # deterministic: start from the most mobile point
    return cand[farthest_point_sampling(p0, k, start=start)], mask
