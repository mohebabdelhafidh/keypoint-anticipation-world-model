"""Show which Eq.(1) filter criterion rejects points, per episode."""
import argparse, glob
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--split", default="train")
ap.add_argument("--theta", type=float, default=6.0)
ap.add_argument("--min-vis", type=float, default=0.6)
ap.add_argument("--size", type=int, default=128)
a = ap.parse_args()

print(f"{'episode':12s} {'T':>4s} {'N':>4s} | {'vis_ok':>6s} {'inside':>6s} {'moves':>6s} | {'all':>4s} | top-3 max-disp (px)")
for f in sorted(glob.glob(f"{a.data}/tracks/{a.split}/ep_*.npz")):
    d = np.load(f)
    tr, vis = d["tracks"], d["vis"].astype(np.float32)
    T, N, _ = tr.shape
    vis_ok = vis.mean(0) >= a.min_vis
    inside = ((tr >= -2) & (tr <= a.size + 1)).all(axis=(0, 2))
    disp = np.zeros(N, dtype=np.float32)
    for s in range(0, N, 128):
        x = tr[:, s:s + 128]
        disp[s:s + 128] = np.linalg.norm(x[:, None] - x[None], axis=-1).max(axis=(0, 1))
    moves = disp >= a.theta
    allok = vis_ok & inside & moves
    top = np.sort(disp)[::-1][:3].round(1)
    flag = "  <-- would be skipped" if allok.sum() < 2 else ""
    print(f"{Path(f).stem:12s} {T:4d} {N:4d} | {vis_ok.sum():6d} {inside.sum():6d} {moves.sum():6d} | {allok.sum():4d} | {top}{flag}")
