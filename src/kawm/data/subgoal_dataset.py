"""Loads subgoal sequences + DINOv2 features into memory (small enough for the GPU).

goal=False: feats = first-frame tokens (N, 17, 384)
goal=True : feats = first-frame tokens followed by last-frame (goal) tokens (N, 34, 384)
"""
import glob
from pathlib import Path

import numpy as np
import torch

SCALE = 64.0  # pixels -> [-1, 1] for 128px images: x_norm = px / 64 - 1


class SubgoalData:
    def __init__(self, root="data", split="train", jmin=2, jmax=11, k=8, goal=False, device="cpu"):
        P, F, J, names = [], [], [], []
        for f in sorted(glob.glob(f"{root}/subgoals/{split}/ep_*.npz")):
            name = Path(f).stem
            ff = Path(root) / "feats" / split / f"{name}.npy"
            gf = Path(root) / "feats_goal" / split / f"{name}.npy"
            if not ff.exists() or (goal and not gf.exists()):
                continue
            sg = np.load(f)["subgoals"]  # (J+1, K, 2) pixels, row 0 = initial keypoints
            n_goals = sg.shape[0] - 1
            if sg.shape[1] != k or not (jmin <= n_goals <= jmax):
                continue
            pad = np.repeat(sg[-1:], jmax + 1 - sg.shape[0], axis=0)  # repeat last goal
            P.append(np.concatenate([sg, pad], 0))
            feat = np.load(ff).astype(np.float32)
            if goal:
                feat = np.concatenate([feat, np.load(gf).astype(np.float32)], 0)
            F.append(feat)
            J.append(n_goals)
            names.append(name)
        self.names = names
        self.P = (torch.from_numpy(np.stack(P)).float() / SCALE - 1.0).to(device)  # (N, jmax+1, K, 2)
        self.feats = torch.from_numpy(np.stack(F)).to(device)                       # (N, 17 or 34, 384)
        self.J = torch.tensor(J, dtype=torch.long, device=device)                   # (N,)
        self.n = len(names)
