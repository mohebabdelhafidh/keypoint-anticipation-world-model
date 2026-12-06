"""tracks -> keypoints (Eq.1) -> keyframes (Eq.2) -> subgoal dataset.

Output: data/<out>/<split>/ep_XXXXX.npz
  point_idx (K,), keyframes (J+1,), kp_tracks (T,K,2), subgoals (J+1,K,2) [pixels], vis (J+1,K) bool
  vis = tracker visibility (> 0.5) of each selected keypoint at each keyframe.
Default output folder name: subgoals_k{K}_m{min_step}_M{max_step}. Overlay PNGs (--viz N) go to outputs/viz_<out>/.
"""
import argparse, glob
from pathlib import Path
import cv2
import numpy as np
import yaml
from tqdm import tqdm

from kawm.keypoints.select import select_keypoints
from kawm.keypoints.keyframes import select_keyframes

COLORS = [(255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 200, 0),
          (200, 64, 255), (0, 220, 220), (255, 128, 0), (160, 160, 160)]


def overlay(images, kp, keys, scale=3):
    tiles = []
    for j, t in enumerate(keys):
        im = cv2.resize(images[t], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).copy()
        for k in range(kp.shape[1]):
            c = COLORS[k % len(COLORS)]
            path = (kp[: t + 1, k] * scale).astype(np.int32)
            if len(path) > 1:
                cv2.polylines(im, [path.reshape(-1, 1, 2)], False, c, 1, cv2.LINE_AA)
            cv2.circle(im, tuple((kp[t, k] * scale).astype(int)), 5, c, -1, cv2.LINE_AA)
        cv2.putText(im, f"j={j} t={t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    return np.concatenate(tiles, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--viz", type=int, default=0)
    ap.add_argument("--k", type=int, default=0, help="keypoints per episode (0 = from config)")
    ap.add_argument("--min-step", type=int, default=0, help="m in Eq.2 (0 = from config)")
    ap.add_argument("--max-step", type=int, default=0, help="M in Eq.2 (0 = from config)")
    ap.add_argument("--out", default="", help="output folder name under data/ (default: auto)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    kc = cfg["keypoints"]
    size = cfg["data"]["image_size"]
    K = a.k or kc["num_points"]
    m = a.min_step or kc["keyframe_min_step"]
    M = a.max_step or kc["keyframe_max_step"]
    out_name = a.out or f"subgoals_k{K}_m{m}_M{M}"
    print(f"K={K} min_step={m} max_step={M} -> {a.data}/{out_name}")
    viz_dir = Path(f"outputs/viz_{out_name}")
    if a.viz:
        viz_dir.mkdir(parents=True, exist_ok=True)

    stats = {"eps": 0, "skipped": 0, "J": []}
    for split in a.splits:
        files = sorted(glob.glob(f"{a.data}/tracks/{split}/ep_*.npz"))
        out_dir = Path(a.data) / out_name / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, f in enumerate(tqdm(files, desc=split)):
            tr = np.load(f)
            tracks, vis = tr["tracks"], tr["vis"]
            idx, _ = select_keypoints(tracks, vis, k=K, image_size=size,
                                      theta_px=kc["motion_threshold_px"])
            if len(idx) < 2:
                stats["skipped"] += 1
                continue
            kp = tracks[:, idx]
            keys = select_keyframes(kp, m=m, M=M)
            name = Path(f).name
            vis_kf = vis[keys][:, idx] > 0.5                                  # (J+1, K)
            np.savez_compressed(out_dir / name, point_idx=idx, keyframes=keys,
                                kp_tracks=kp.astype(np.float32), subgoals=kp[keys].astype(np.float32),
                                vis=vis_kf)
            stats["eps"] += 1
            stats["J"].append(len(keys) - 1)
            if a.viz and split == "train" and n < a.viz:
                images = np.load(f.replace("/tracks/", "/"), allow_pickle=True)["images"]
                cv2.imwrite(str(viz_dir / f"{Path(name).stem}.png"),
                            cv2.cvtColor(overlay(images, kp, keys), cv2.COLOR_RGB2BGR))
    J = np.array(stats["J"]) if stats["J"] else np.zeros(1)
    print(f"built {stats['eps']} episodes | skipped (<2 moving keypoints) {stats['skipped']} "
          f"| subgoals/episode min/mean/max = {J.min()}/{J.mean():.1f}/{J.max()}")


if __name__ == "__main__":
    main()
