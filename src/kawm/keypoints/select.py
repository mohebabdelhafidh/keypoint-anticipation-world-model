"""Keypoint selection (ReLAM Eq. 1, SAM-free variant, relaxed filter).

Candidates are CoTracker grid points seeded on frame 0. A point is kept if it
moves enough (max pairwise displacement >= theta), is visible in enough frames,
and is inside the image in enough frames. If too few points pass, the
visibility/inside requirements are relaxed tier by tier, because the arm is
often occluded or partly out of frame. Farthest Point Sampling then picks K
spatially diverse survivors.
"""
import numpy as np

# (min visible fraction, min inside-image fraction), strictest first
TIERS = [(0.6, 1.0), (0.4, 0.8), (0.2, 0.6), (0.0, 0.4)]


def motion_filter(tracks, vis, image_size=128, theta_px=6.0, min_vis=0.6,
                  min_inside=1.0, margin=2.0):
    """tracks (T,N,2) px, vis (T,N). Returns boolean mask (N,) and max displacement (N,)."""
    T, N, _ = tracks.shape
    vis_frac = np.asarray(vis, dtype=np.float32).mean(0)
    inside_frac = ((tracks >= -margin) & (tracks <= image_size - 1 + margin)).all(axis=-1).mean(0)
    max_disp = np.zeros(N, dtype=np.float32)
    for s in range(0, N, 128):
        tr = tracks[:, s:s + 128]
        d = np.linalg.norm(tr[:, None] - tr[None], axis=-1)  # (T,T,n)
        max_disp[s:s + 128] = d.max(axis=(0, 1))
    mask = (vis_frac >= min_vis) & (inside_frac >= min_inside) & (max_disp >= theta_px)
    return mask, max_disp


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


def select_keypoints(tracks, vis, k=8, min_keep=8, **filter_kw):
    """Returns indices (<=k,) into the N tracked points, plus the candidate mask.

    Uses the strictest tier that yields at least min(k, min_keep) candidates;
    if none does, the most relaxed tier is used.
    """
    need = min(k, min_keep)
    for min_vis, min_inside in TIERS:
        mask, max_disp = motion_filter(tracks, vis, min_vis=min_vis, min_inside=min_inside, **filter_kw)
        if mask.sum() >= need:
            break
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return cand, mask
    p0 = tracks[0, cand]
    start = int(max_disp[cand].argmax())  # deterministic: start from the most mobile point
    return cand[farthest_point_sampling(p0, k, start=start)], mask
