"""Oracle check: how much would knowing the TRUE final keypoints help? (No training.)

A: straight line start -> true goal, spread over the TRUE number of subgoal steps J
B: straight line start -> true goal, spread over a FIXED number of steps (median J of train)
C: jump to the true goal at step 1
stay: keypoints never move (reference)
Errors: per-episode mean per-keypoint L2 in pixels (128px images), same convention as script 07.
These use information a real model does not have, so they are upper bounds on the benefit of goal input.
"""
import argparse

import numpy as np
import torch

from kawm.data.subgoal_dataset import SCALE, SubgoalData

S = 11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()

    tr = SubgoalData(a.data, "train")
    va = SubgoalData(a.data, "val")
    Jm = float(tr.J.float().median())
    print(f"val episodes {va.n} | median J (train) = {Jm:.0f}")

    P, J = va.P, va.J
    N = va.n
    ar = torch.arange(N)
    P0 = P[:, 0]                      # (N,K,2)
    PG = P[ar, J]                     # (N,K,2) true final keypoints
    tgt = P[:, 1:]                    # (N,S,K,2)
    valid = torch.arange(S)[None] < J[:, None]
    j = torch.arange(1, S + 1).float()[None, :, None, None]

    def line(steps):
        frac = torch.clamp(j / steps.view(-1, 1, 1, 1), max=1.0)
        return P0[:, None] + frac * (PG - P0)[:, None]

    preds = {
        "stay": P0[:, None].expand(-1, S, -1, -1),
        "A: line, true J": line(J.float()),
        f"B: line, J={Jm:.0f}": line(torch.full((N,), Jm)),
        "C: jump to goal": PG[:, None].expand(-1, S, -1, -1),
    }

    print(f"\n{'':18s} {'mean':>6s} {'median':>7s} | per-step error (px), steps 1-11")
    for name, p in preds.items():
        e = (p - tgt).norm(dim=-1).mean(-1) * SCALE                  # (N,S)
        per_ep = (e * valid).sum(1) / J
        per_step = [e[:, k][valid[:, k]].mean().item() if valid[:, k].any() else float("nan") for k in range(S)]
        print(f"{name:18s} {per_ep.mean():6.2f} {per_ep.median():7.2f} | " + " ".join(f"{x:5.1f}" for x in per_step))

    gap = (PG - P0).norm(dim=-1).mean(-1) * SCALE
    print(f"\nstart->goal keypoint distance: mean {gap.mean():.1f} px, median {gap.median():.1f} px")


if __name__ == "__main__":
    main()
