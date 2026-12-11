"""Embed each episode's instruction with a frozen all-MiniLM-L6-v2 (384-d, mean-pooled, L2-normalized).

Output: data/text/<split>/ep_XXXXX.npy  (384,) float32; episodes without an instruction get an all-zero vector.
Prints coverage and how many distinct instructions there are (and how many val instructions also occur in train).
"""
import argparse, glob
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_instruction(path):
    with np.load(path, allow_pickle=True) as d:
        try:
            x = d["instruction"]
            x = x.item() if getattr(x, "shape", None) == () else x
            x = x.decode() if isinstance(x, bytes) else str(x)
        except Exception:
            x = ""
    return " ".join(x.split()).lower()


@torch.inference_mode()
def embed(texts, tok, model, device, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out.append(F.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    all_txt = {}
    for split in a.splits:
        files = sorted(glob.glob(f"{a.data}/{split}/ep_*.npz"))
        names = [Path(f).stem for f in files]
        texts = [read_instruction(f) for f in files]
        uniq = sorted({t for t in texts if t})
        emb = dict(zip(uniq, embed(uniq, tok, model, device))) if uniq else {}
        out_dir = Path(a.data) / "text" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, t in zip(names, texts):
            np.save(out_dir / f"{n}.npy", emb[t] if t else np.zeros(384, np.float32))
        all_txt[split] = texts
        nz = [t for t in texts if t]
        cnt = Counter(nz)
        print(f"[{split}] episodes {len(texts)} | with instruction {len(nz)} ({len(nz) / len(texts) * 100:.0f}%) | "
              f"distinct {len(cnt)} | appearing once {sum(1 for c in cnt.values() if c == 1)} | "
              f"mean words {np.mean([len(t.split()) for t in nz]):.1f}")
        print("   most common: " + " | ".join(f"{t!r} x{c}" for t, c in cnt.most_common(5)))
    if "train" in all_txt and "val" in all_txt:
        tr = set(t for t in all_txt["train"] if t)
        va = [t for t in all_txt["val"] if t]
        print(f"val instructions that also occur (exact text) in train: {sum(t in tr for t in va)}/{len(va)} "
              f"({np.mean([t in tr for t in va]) * 100:.0f}%)")


if __name__ == "__main__":
    main()
