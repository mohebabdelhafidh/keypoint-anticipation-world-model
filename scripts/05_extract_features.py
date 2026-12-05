"""DINOv2-small features of one frame per episode: CLS token + (pool x pool) pooled patch tokens.

--frame first -> data/feats[_pN]/<split>/        (start image)
--frame last  -> data/feats_goal[_pN]/<split>/   (final image, used as the goal)
--pool N      -> N x N average-pooled patch grid (4 = original, 16 = full DINOv2 grid, no pooling)
pool 4 keeps the original folder names; other values get a _pN suffix.
Tokens per frame = 1 + N*N.
"""
import argparse, glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--splits", nargs="+", default=["train", "val"])
ap.add_argument("--frame", choices=["first", "last"], default="first")
ap.add_argument("--pool", type=int, default=4, choices=[1, 2, 4, 8, 16])
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).half().eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
sub = ("feats" if a.frame == "first" else "feats_goal") + ("" if a.pool == 4 else f"_p{a.pool}")
pick = 0 if a.frame == "first" else -1

for split in a.splits:
    out_dir = Path(a.data) / sub / split
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [Path(f).stem for f in sorted(glob.glob(f"{a.data}/subgoals/{split}/ep_*.npz"))]
    for i in tqdm(range(0, len(names), a.bs), desc=f"{split} ({a.frame}, pool {a.pool})"):
        chunk = names[i:i + a.bs]
        imgs = []
        for n in chunk:
            with np.load(f"{a.data}/{split}/{n}.npz", allow_pickle=True) as d:
                imgs.append(d["images"][pick])
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(dev).float() / 255
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = ((x - mean) / std).half()
        with torch.inference_mode():
            h = model(pixel_values=x).last_hidden_state.float()          # (B, 257, 384)
        patches = h[:, 1:].reshape(-1, 16, 16, h.shape[-1]).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(patches, a.pool).flatten(2).transpose(1, 2)  # (B, pool^2, 384)
        tok = torch.cat([h[:, :1], pooled], 1).cpu().numpy().astype(np.float16)     # (B, 1+pool^2, 384)
        for n, t in zip(chunk, tok):
            np.save(out_dir / f"{n}.npy", t)
print("done ->", sub)
