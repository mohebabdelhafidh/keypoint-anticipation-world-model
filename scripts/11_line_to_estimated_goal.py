"""Straight-line paths to an ESTIMATED goal (DINOv2 patch matching) vs the true goal. No training.

Rows (val split, pixels on 128px images, per-episode mean over valid subgoal steps):
  stay                         : keypoints never move
  line -> true goal,  J=fixed  : oracle goal, fixed number of steps (a real model does not know J)
  line -> est. goal,  J=fixed  : patch-matched goal, fixed number of steps   <- the realistic one
  line -> est. goal,  true J   : patch-matched goal, true number of steps
  line -> true goal,  true J   : oracle, best case
Columns:
  all keypoints  : every keypoint counts (same convention as scripts 07/08)
  visible only   : only keypoints the tracker marks visible (vis > 0.5) at that subgoal's frame
Needs feats_p16 and feats_goal_p16 (script 05 with --pool 16) and data/tracks.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from kawm.data.subgoal_dataset import SubgoalData

S, G, CELL, SIZE = 11, 16, 8.0, 128.0


def patch_centers():
    c = (torch.arange(G).float() + 0.5) * CELL
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx, yy], -1).view(-1, 2)  # (256,2) as (x,y); index = gy*16 + gx


def match_goal(first, goal, start_px, tau):
    """Soft patch matching: start-keypoint feature (first frame) -> location in the goal frame."""
    N, K, _ = start_px.shape
    fmap = first[:, 1:].reshape(N, G, G, -1).permute(0, 3, 1, 2)                    # (N,C,16,16)
    grid = (start_px.clamp(0, SIZE - 1) / SIZE * 2 - 1).view(N, 1, K, 2)
    fs = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0].permute(0, 2, 1)
    fs = F.normalize(fs, dim=-1)                                                    # (N,K,C)
    fg = F.normalize(goal[:, 1:], dim=-1)                                           # (N,256,C)
    sim = torch.einsum("nkc,npc->nkp", fs, fg)
    return torch.einsum("nkp,pd->nkd", F.softmax(sim / tau, dim=-1), patch_centers())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--fixed-steps", type=int, default=4, help="fixed number of subgoal steps (median J of train = 4)")
    a = ap.parse_args()

    va = SubgoalData(a.data, "val", goal=True, pool=16)
    ntok = va.n_tok
    first, goal = va.feats[:, :ntok], va.feats[:, ntok:]
    N, ar, J = va.n, torch.arange(va.n), va.J
    P = (va.P + 1.0) * 64.0                    # pixels (N, S+1, K, 2)
    K = P.shape[2]
    P0, PG, tgt = P[:, 0], P[ar, J], P[:, 1:]
    est = match_goal(first, goal, P0, a.tau).clamp(0, SIZE - 1)
    valid = torch.arange(S)[None] < J[:, None]  # (N,S)

    # tracker visibility at each subgoal's frame
    vis = torch.zeros(N, S, K, dtype=torch.bool)
    for i, name in enumerate(va.names):
        sg = np.load(f"{a.data}/subgoals/val/{name}.npz")
        keys, idx = sg["keyframes"], sg["point_idx"]
        v = np.load(f"{a.data}/tracks/val/{name}.npz")["vis"]                      # (T,N)
        for j in range(1, len(keys)):
            vis[i, j - 1] = torch.from_numpy(v[keys[j], idx] > 0.5)
    w = vis & valid[..., None]
    print(f"val episodes {N} | keypoints {K} | share of valid (step, keypoint) entries marked visible: "
          f"{w.sum().item() / (valid.sum().item() * K) * 100:.1f}%")
    print(f"episodes with at least one visible entry: {(w.sum((1, 2)) > 0).sum().item()}\n")

    j_idx = torch.arange(1, S + 1).float()[None, :, None, None]

    def line(goal_px, steps):
        frac = torch.clamp(j_idx / steps.view(-1, 1, 1, 1), max=1.0)
        return P0[:, None] + frac * (goal_px - P0)[:, None]

    fixed = torch.full((N,), float(a.fixed_steps))
    preds = {
        "stay": P0[:, None].expand(-1, S, -1, -1),
        f"line -> true goal, J={a.fixed_steps}": line(PG, fixed),
        f"line -> EST. goal, J={a.fixed_steps}": line(est, fixed),
        "line -> EST. goal, true J": line(est, J.float()),
        "line -> true goal, true J": line(PG, J.float()),
    }

    def report(pred):
        e = (pred - tgt).norm(dim=-1)                                              # (N,S,K)
        all_ep = (e.mean(-1) * valid).sum(1) / J.float()
        cnt = w.sum((1, 2))
        ok = cnt > 0
        vis_ep = (e * w).sum((1, 2))[ok] / cnt[ok]
        return all_ep.mean().item(), vis_ep.mean().item(), all_ep.median().item()

    print(f"{'val error (px)':32s} {'all keypoints':>14s} {'visible only':>13s} {'median (all)':>13s}")
    for name, p in preds.items():
        m_all, m_vis, med = report(p)
        print(f"{name:32s} {m_all:14.2f} {m_vis:13.2f} {med:13.2f}")
    print("\nreference (all keypoints, different method class): trained transformer + goal frame = 27.17 +/- 0.29 px")


if __name__ == "__main__":
    main()
