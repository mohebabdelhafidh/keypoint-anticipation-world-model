"""Track a frame-0 grid through every episode with CoTracker3 (offline).

Output: data/tracks/<split>/ep_XXXXX.npz  with  tracks (T,N,2) float32 px, vis (T,N) float32
Resumable: existing outputs are skipped. First run downloads the CoTracker repo + weights.
"""
import argparse, glob, os
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm


def load_model(device):
    m = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
    return m.to(device).eval()


@torch.inference_mode()
def track(model, images, grid_size, device):
    video = torch.from_numpy(images).permute(0, 3, 1, 2)[None].float().to(device)  # (1,T,3,H,W) 0..255
    tracks, vis = model(video, grid_size=grid_size)
    return tracks[0].float().cpu().numpy(), vis[0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--grid-size", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0, help="only first N episodes per split (0 = all)")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    for split in a.splits:
        files = sorted(glob.glob(f"{a.data}/{split}/ep_*.npz"))
        if a.limit:
            files = files[: a.limit]
        out_dir = Path(a.data) / "tracks" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in tqdm(files, desc=split):
            out = out_dir / Path(f).name
            if out.exists():
                continue
            with np.load(f, allow_pickle=True) as d:
                images = d["images"]
            g = a.grid_size
            while True:
                try:
                    tr, vi = track(model, images, g, device)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    g = max(5, g - 3)
                    if g == 5:
                        raise
                    tqdm.write(f"OOM on {Path(f).name} (T={len(images)}); retrying grid {g}")
            np.savez_compressed(out, tracks=tr.astype(np.float32), vis=vi.astype(np.float32))


if __name__ == "__main__":
    main()
