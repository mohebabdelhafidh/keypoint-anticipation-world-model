import glob, sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
Path("outputs").mkdir(exist_ok=True)

def instr(d):
    try:
        v = d["instruction"]
        v = v.item() if getattr(v, "shape", None) == () else v
        return v.decode() if isinstance(v, bytes) else str(v)
    except Exception:
        return ""

for split in ("train", "val"):
    files = sorted(glob.glob(str(root / split / "ep_*.npz")))
    if not files:
        print(f"[{split}] no files found"); continue
    lens, with_text = [], 0
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            lens.append(d["states"].shape[0])
            with_text += bool(instr(d).strip())
    lens = np.array(lens)
    print(f"[{split}] {len(files)} eps | T min/mean/max = {lens.min()}/{lens.mean():.1f}/{lens.max()} "
          f"| total frames {lens.sum()} | with instruction {with_text}")

f = sorted(glob.glob(str(root / "train" / "ep_*.npz")))[0]
with np.load(f, allow_pickle=True) as d:
    im, st, ac = d["images"], d["states"], d["actions"]
    print(f"\n{Path(f).name}: images {im.shape} {im.dtype} | states {st.shape} | actions {ac.shape}")
    print("instruction:", repr(instr(d)))
    print("state  min/max:", st.min(0).round(3), st.max(0).round(3))
    print("action min/max:", ac.min(0).round(3), ac.max(0).round(3))
    idx = np.linspace(0, len(im) - 1, 8).astype(int)
    Image.fromarray(np.concatenate([im[i] for i in idx], axis=1)).save("outputs/contact_sheet.png")
    print("saved outputs/contact_sheet.png")
