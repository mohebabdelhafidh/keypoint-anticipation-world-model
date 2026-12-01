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
