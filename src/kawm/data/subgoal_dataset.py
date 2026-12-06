"""Loads subgoal sequences + DINOv2 features into memory (small enough for the GPU).

goal=False: feats = first-frame tokens                     (N, 1+pool^2, 384)
goal=True : feats = first-frame tokens + last-frame tokens (N, 2*(1+pool^2), 384)
pool selects which feature folders are read (4 -> feats/feats_goal, otherwise feats_pN/feats_goal_pN).
sg_dir selects the subgoal folder under data/ (default "subgoals"); k = keypoints per episode expected there.
vis (N, jmax+1, K) bool: tracker visibility of each keypoint at each keyframe (all True for old folders).
"""
import glob
from pathlib import Path

import numpy as np
import torch

SCALE = 64.0  # pixels -> [-1, 1] for 128px images: x_norm = px / 64 - 1


class SubgoalData:
    def __init__(self, root="data", split="train", jmin=2, jmax=11, k=8, goal=False, pool=4,
                 sg_dir="subgoals", device="cpu"):
        sfx = "" if pool == 4 else f"_p{pool}"
        P, V, F, J, names = [], [], [], [], []
        for f in sorted(glob.glob(f"{root}/{sg_dir}/{split}/ep_*.npz")):
            name = Path(f).stem
            ff = Path(root) / f"feats{sfx}" / split / f"{name}.npy"
            gf = Path(root) / f"feats_goal{sfx}" / split / f"{name}.npy"
            if not ff.exists() or (goal and not gf.exists()):
                continue
            with np.load(f) as d:
                sg = d["subgoals"]  # (J+1, K, 2) pixels, row 0 = initial keypoints
                vis = d["vis"] if "vis" in d.files else np.ones(sg.shape[:2], dtype=bool)
            n_goals = sg.shape[0] - 1
            if sg.shape[1] != k or not (jmin <= n_goals <= jmax):
                continue
            n_pad = jmax + 1 - sg.shape[0]
            P.append(np.concatenate([sg, np.repeat(sg[-1:], n_pad, axis=0)], 0))  # repeat last goal
            V.append(np.concatenate([vis, np.repeat(vis[-1:], n_pad, axis=0)], 0))
            feat = np.load(ff).astype(np.float32)
            if goal:
                feat = np.concatenate([feat, np.load(gf).astype(np.float32)], 0)
            F.append(feat)
            J.append(n_goals)
            names.append(name)
        self.names = names
        self.n_tok = 1 + pool * pool  # tokens per frame
        self.P = (torch.from_numpy(np.stack(P)).float() / SCALE - 1.0).to(device)  # (N, jmax+1, K, 2)
        self.vis = torch.from_numpy(np.stack(V)).to(device)                         # (N, jmax+1, K) bool
        self.feats = torch.from_numpy(np.stack(F)).to(device)
        self.J = torch.tensor(J, dtype=torch.long, device=device)                   # (N,)
        self.n = len(names)
