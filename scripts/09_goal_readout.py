"""Goal read-out test: can the final keypoints be predicted from the start keypoints + image features?

Variants:
  p0_only    : start keypoints only (no image)
  first_only : start keypoints + first-frame tokens
  first+goal : start keypoints + first-frame tokens + last-frame (goal) tokens
--pool N selects the feature resolution (4 = original 4x4 pooled grid, 8, 16 = full DINOv2 grid).
Metrics (per-episode mean over the 8 keypoints, pixels on 128px images, val set):
  slot    : keypoint slot i predicted vs slot i true
  matched : order-invariant (Hungarian) matching between predicted and true keypoints
Same train/dev split as script 07 (dev = 10% of train, chosen with generator seed 123).
"""
import argparse, copy

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from kawm.data.subgoal_dataset import SCALE, SubgoalData


class GoalReadout(nn.Module):
    def __init__(self, n_ctx, feat_dim=384, k=8, d=128, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.k, self.n_ctx = k, n_ctx
        if n_ctx > 0:
            self.proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
            self.pos = nn.Parameter(torch.zeros(1, n_ctx, d))
        self.pt = nn.Sequential(nn.Linear(k * 2, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k * 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, feats, p0):
        q = self.pt(p0.flatten(1))[:, None]                       # (B,1,d)
        x = torch.cat([self.proj(feats) + self.pos, q], 1) if self.n_ctx > 0 else q
        out = self.enc(x)[:, -1]
        return p0 + self.head(out).view(-1, self.k, 2)           # predict the goal as start + offset


def slot_err(pred, true):
    return (pred - true).norm(dim=-1).mean(-1) * SCALE            # (B,)


def matched_err(pred, true):
    d = torch.cdist(pred, true).cpu().numpy()                      # (B,K,K)
    out = []
    for m in d:
        r, c = linear_sum_assignment(m)
        out.append(m[r, c].mean())
    return torch.tensor(out) * SCALE


def feats_for(variant, d):
    if variant == "p0_only":
        return None
    return d.feats[:, :d.n_tok] if variant == "first_only" else d.feats


def train_one(variant, seed, tr, trn_idx, dev_idx, va, epochs, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ftr, fva = feats_for(variant, tr), feats_for(variant, va)
    n_ctx = 0 if ftr is None else ftr.shape[1]
    model = GoalReadout(n_ctx).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ar = torch.arange(tr.n, device=device)
    P0, PG = tr.P[:, 0], tr.P[ar, tr.J]

    def run(m, f, p0, idx):
        return m(None if f is None else f[idx], p0[idx])

    best = (float("inf"), 0, None)
    for ep in range(1, epochs + 1):
        model.train()
        perm = trn_idx[torch.randperm(len(trn_idx), device=device)]
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            loss = ((run(model, ftr, P0, idx) - PG[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            d_err = slot_err(run(model, ftr, P0, dev_idx), PG[dev_idx]).mean().item()
        if d_err < best[0]:
            best = (d_err, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval()
    va_ar = torch.arange(va.n, device=device)
    vP0, vPG = va.P[:, 0], va.P[va_ar, va.J]
    with torch.no_grad():
        pred = model(None if fva is None else fva, vP0)
    return slot_err(pred, vPG).mean().item(), matched_err(pred, vPG).mean().item(), best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pool", type=int, default=4, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--variants", nargs="+", default=["p0_only", "first_only", "first+goal"],
                    choices=["p0_only", "first_only", "first+goal"])
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = SubgoalData(a.data, "train", goal=True, pool=a.pool, device=device)
    va = SubgoalData(a.data, "val", goal=True, pool=a.pool, device=device)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(tr.n, generator=g).to(device)
    n_dev = tr.n // 10
    dev_idx, trn_idx = perm[:n_dev], perm[n_dev:]
    print(f"train {len(trn_idx)} | dev {n_dev} | val {va.n} | pool {a.pool} ({tr.n_tok} tokens per frame)")

    ar = torch.arange(va.n, device=device)
    vP0, vPG = va.P[:, 0], va.P[ar, va.J]
    tar = torch.arange(tr.n, device=device)
    mean_off = (tr.P[tar, tr.J] - tr.P[:, 0])[trn_idx].mean(0, keepdim=True)
    print(f"start->goal distance (val): {slot_err(vP0, vPG).mean():.1f} px\n")

    rows = {
        "stay (goal = start)": (slot_err(vP0, vPG).mean().item(), matched_err(vP0, vPG).mean().item(), None),
        "mean offset": (slot_err(vP0 + mean_off, vPG).mean().item(), matched_err(vP0 + mean_off, vPG).mean().item(), None),
    }
    results = {}
    for variant in a.variants:
        runs = []
        for s in a.seeds:
            slot, matched, ep = train_one(variant, s, tr, trn_idx, dev_idx, va, a.epochs, device)
            runs.append((slot, matched))
            print(f"[{variant}] seed {s}: best dev epoch {ep:2d} | VAL slot {slot:.2f} px | matched {matched:.2f} px", flush=True)
        results[variant] = np.array(runs)

    print(f"\npool {a.pool}: final-keypoint error on val (px)")
    print(f"{'':28s} {'slot':>16s} {'matched (order-free)':>22s}")
    for name, (s, m, _) in rows.items():
        print(f"{name:28s} {s:16.2f} {m:22.2f}")
    for name, r in results.items():
        print(f"{name:28s} {r[:, 0].mean():9.2f} +/- {r[:, 0].std():4.2f} {r[:, 1].mean():14.2f} +/- {r[:, 1].std():4.2f}")


if __name__ == "__main__":
    main()
