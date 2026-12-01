#!/usr/bin/env bash
# setup_project.sh — run from ~/keypoint-anticipation-world-model
set -euo pipefail

[[ -d .git ]] || { echo "Run this from the repo root (no .git found)"; exit 1; }
command -v python3 >/dev/null || { echo "python3 missing"; exit 1; }
python3 -c "import venv, ensurepip" 2>/dev/null || {
  echo "Missing python3-venv. Run: sudo apt update && sudo apt install -y python3-venv python3-dev"; exit 1; }

# ---------- directory layout ----------
mkdir -p src/kawm/{data,keypoints,models,planning,viz} configs scripts tests docs checkpoints outputs
for d in src/kawm src/kawm/{data,keypoints,models,planning,viz}; do touch "$d/__init__.py"; done
touch data/.gitkeep checkpoints/.gitkeep outputs/.gitkeep

# ---------- .gitignore ----------
cat > .gitignore <<'EOF'
# environments
.venv/
venv/
__pycache__/
*.py[cod]
*.egg-info/
.ipynb_checkpoints/
.pytest_cache/
.ruff_cache/

# data (never commit episodes)
data/*
!data/.gitkeep
!data/README.md
*.npz
*.tfrecord*
raw/

# training artifacts
checkpoints/*
!checkpoints/.gitkeep
outputs/*
!outputs/.gitkeep
runs/
wandb/
lightning_logs/
*.pt
*.pth
*.ckpt
*.safetensors

# OS / editor
.DS_Store
.vscode/
.idea/
EOF

# ---------- requirements ----------
cat > requirements.txt <<'EOF'
# torch/torchvision are installed separately (CUDA 12.8 wheels, needed for RTX 50-series / Blackwell)
numpy>=1.26
pillow>=10.0
opencv-python-headless>=4.9
pygame>=2.5
scipy>=1.11
scikit-learn>=1.3
matplotlib>=3.8
tqdm>=4.66
pyyaml>=6.0
einops>=0.7
tensorboard>=2.15
imageio>=2.34
transformers>=4.40   # frozen DINOv2 features
EOF

cat > requirements-dev.txt <<'EOF'
pytest>=8.0
ruff>=0.4
EOF

cat > pyproject.toml <<'EOF'
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "kawm"
version = "0.1.0"
description = "Keypoint-anticipation world model on BridgeData V2 (ReLAM-inspired, single local GPU)"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
EOF

# ---------- config ----------
cat > configs/default.yaml <<'EOF'
data:
  train_dir: data/train
  val_dir: data/val
  image_size: 128
keypoints:
  num_points: 8          # paper uses 4; Bridge scenes are more cluttered
  motion_threshold_px: 6 # Theta in Eq.(1), scaled for 128px images
  keyframe_min_step: 3   # m in Eq.(2)
  keyframe_max_step: 12  # M in Eq.(2)
anticipation:
  arch: transformer      # gru | transformer | mlstm
  dim: 256
  layers: 6
  heads: 8
  dropout: 0.1
  lr: 3.0e-4
  batch_size: 32
reward:
  subgoal_threshold_px: 4
  success_bonus: 1.0
runtime:
  device: cuda
  amp: bf16
  seed: 0
EOF

# ---------- README ----------
cat > README.md <<'EOF'
# keypoint-anticipation-world-model

Local, single-GPU (RTX 5050 8 GB, Ubuntu WSL) robot world-model and behavior system on
BridgeData V2, inspired by ReLAM (Tang et al., ICML 2026).

1. **Keypoint/keyframe subgoal anticipation** (GRU / causal Transformer / mLSTM)
2. **128x128 visual rendering** with predicted keypoint waypoints overlaid
3. **Closed-loop behavior**: subgoal-distance rewards, CEM/MPPI or offline RL, interactive viewer

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install --upgrade pip wheel setuptools
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt -r requirements-dev.txt
    pip install -e .
    python scripts/00_check_env.py

## Data (not tracked by git)
Converted 128x128 episodes live in `data/train` (1,200) and `data/val` (200) as `ep_XXXXX.npz`:
`images (T,128,128,3) uint8`, `states (T,7)`, `actions (T,7)`, `instruction` (str or "").

    python scripts/01_inspect_data.py data

## Layout
    configs/   hyperparameters      src/kawm/   package (data, keypoints, models, planning, viz)
    scripts/   entry points         tests/      unit tests
EOF

cat > data/README.md <<'EOF'
Place converted episodes here: data/train/ep_*.npz and data/val/ep_*.npz (git-ignored).
EOF

# ---------- scripts ----------
cat > scripts/00_check_env.py <<'EOF'
import importlib, os, platform, sys
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import torch

print("python  :", sys.version.split()[0], "|", platform.platform())
print("torch   :", torch.__version__, "| cuda build:", torch.version.cuda)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu     : {p.name} | {p.total_memory / 2**30:.1f} GiB | capability {torch.cuda.get_device_capability(0)}")
    print("arch list:", torch.cuda.get_arch_list(), "(need sm_120 for RTX 50-series)")
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    (x @ x).sum().item()
    print("bf16 matmul OK")
else:
    print("CUDA NOT available: check `nvidia-smi` in WSL and that torch is a cu128 build")
for m in ("numpy", "PIL", "cv2", "pygame", "scipy", "sklearn", "einops", "transformers", "yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:13s} OK", getattr(mod, "__version__", ""))
    except Exception as e:
        print(f"{m:13s} FAIL: {e}")
EOF

cat > scripts/01_inspect_data.py <<'EOF'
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
EOF

cat > tests/test_smoke.py <<'EOF'
def test_import():
    import kawm  # noqa: F401
EOF

# ---------- venv + installs ----------
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .

echo
echo "Done. In your shell run:  source .venv/bin/activate"
echo "Then:  python scripts/00_check_env.py && python scripts/01_inspect_data.py data"
echo "Verify nothing from data/ is tracked:  git status --short"
