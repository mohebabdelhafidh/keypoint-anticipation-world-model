"""Training-free goal localization by DINOv2 patch matching + label-noise check.

For each start keypoint: bilinearly interpolate its DINOv2 feature from the first-frame 16x16 grid, compare
(cosine) with all 256 patches of the last frame, and predict the best-matching location.
  argmax : center of the best patch (8 px cells on a 128 px image)
  soft   : softmax(sim/tau)-weighted average of patch centers
'floor' = error from snapping the TRUE final keypoint to the nearest patch center (resolution limit, ~3 px expected).
Also reports the tracker's visibility at the last frame for the final keypoints and error split by visibility.
All errors: pixels on 128px images, val split, pool-16 features (needs feats_p16 and feats_goal_p16).
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from kawm.data.subgoal_dataset import SubgoalData

G, CELL, SIZE = 16, 8.0, 128.0


def patch_centers():
    c = (torch.arange(G).float() + 0.5) * CELL
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx, yy], -1).view(-1, 2)  # (256,2) as (x,y); index = gy*16 + gx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--tau", type=float, default=0.02)
    a = ap.parse_args()

    va = SubgoalData(a.data, "val", goal=True, pool=16)
    ntok = va.n_tok  # 257
    first, goal = va.feats[:, :ntok], va.feats[:, ntok:]
    N = va.n
    ar = torch.arange(N)
    start_px = (va.P[:, 0] + 1.0) * 64.0            # (N,K,2)
    goal_px = (va.P[ar, va.J] + 1.0) * 64.0         # (N,K,2)
    K = start_px.shape[1]
    print(f"val episodes {N}, keypoints per episode {K}")

    # feature of each start keypoint (bilinear from the 16x16 grid)
    fmap = first[:, 1:].reshape(N, G, G, -1).permute(0, 3, 1, 2)            # (N,C,16,16)
    grid = (start_px.clamp(0, SIZE - 1) / SIZE * 2 - 1).view(N, 1, K, 2)
    fs = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0].permute(0, 2, 1)
    fs = F.normalize(fs, dim=-1)                                            # (N,K,C)
    fg = F.normalize(goal[:, 1:], dim=-1)                                   # (N,256,C)
    sim = torch.einsum("nkc,npc->nkp", fs, fg)                              # (N,K,256)
    cen = patch_centers()
    pred_arg = cen[sim.argmax(-1)]                                          # (N,K,2)
    pred_soft = torch.einsum("nkp,pd->nkd", F.softmax(sim / a.tau, dim=-1), cen)

    snap = cen[(goal_px.clamp(0, SIZE - 1) // CELL).long()[..., 1] * G + (goal_px.clamp(0, SIZE - 1) // CELL).long()[..., 0]]

    def err(p):
        return (p - goal_px).norm(dim=-1)                                   # (N,K)

    # visibility of final keypoints at the last frame (tracker output)
    vis = np.zeros((N, K), dtype=bool)
    for i, name in enumerate(va.names):
        idx = np.load(f"{a.data}/subgoals/val/{name}.npz")["point_idx"]
        vis[i] = np.load(f"{a.data}/tracks/val/{name}.npz")["vis"][-1, idx] > 0.5
    vis = torch.from_numpy(vis)
    inb = ((goal_px >= 0) & (goal_px <= SIZE - 1)).all(-1)

    print(f"\nfinal keypoints visible at the last frame (tracker): {vis.float().mean() * 100:.1f}%"
          f" | inside the image: {inb.float().mean() * 100:.1f}%")
    print(f"episodes where at least half of the keypoints are NOT visible at the end: "
          f"{((~vis).float().mean(1) >= 0.5).float().mean() * 100:.1f}%\n")

    rows = {
        "stay (start location)": err(start_px),
        "floor (snap true goal to patch)": err(snap),
        "patch match: argmax": err(pred_arg),
        f"patch match: soft (tau={a.tau})": err(pred_soft),
    }
    print(f"{'final-keypoint error (px)':34s} {'all':>7s} {'visible':>9s} {'not visible':>12s} {'median':>8s}")
    for name, e in rows.items():
        print(f"{name:34s} {e.mean():7.2f} {e[vis].mean():9.2f} {e[~vis].mean() if (~vis).any() else float('nan'):12.2f} {e.median():8.2f}")
    print("\nreference: learned read-out with first+goal features was about 20.6 px (slot error).")


if __name__ == "__main__":
    main()
