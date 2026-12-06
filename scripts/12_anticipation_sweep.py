"""Anticipation sweep: causal Transformer + first/goal frame features, one configuration per run, several seeds.

--sg NAME       subgoal folder under data/ (made by 03_build_subgoals.py)
--k K           keypoints per episode in that folder
--mask-hidden   ignore keypoints the tracker marks invisible at the TARGET subgoal, in the loss and when choosing
                the best epoch (on the dev slice). Inputs (previous subgoals) are not masked.
Epoch choice: best DEV error (10% of train, same split seed as script 07), never the val set.
Reported on val, rollout mode, pixels on 128px images:
  all     = every keypoint counts (same convention as scripts 07/08/11)
  visible = only keypoints the tracker marks visible at the target subgoal
Errors depend on K and on the keyframes, so compare configurations by the GAIN over 'stay', not absolute px.
"""
import argparse, copy

import numpy as np
import torch

from kawm.data.subgoal_dataset import SCALE, SubgoalData
from kawm.models.anticipation import AnticipationModel, rollout

S = 11


class Sub:
    def __init__(self, d, idx):
        self.P, self.J, self.vis, self.feats = d.P[idx], d.J[idx], d.vis[idx], d.feats[idx]
        self.n = len(idx)


def weights(d, all_keypoints):
    v = (torch.arange(S, device=d.J.device)[None] < d.J[:, None])[..., None].expand(-1, -1, d.P.shape[2])
    return v if all_keypoints else (v & d.vis[:, 1:])          # (B,S,K) bool


def episode_errors(pred, d):
    e = (pred - d.P[:, 1:]).norm(dim=-1) * SCALE                 # (B,S,K) px
    wa, wv = weights(d, True).float(), weights(d, False).float()
    all_ep = (e * wa).sum((1, 2)) / wa.sum((1, 2))
    cnt = wv.sum((1, 2))
    vis_ep = torch.where(cnt > 0, (e * wv).sum((1, 2)) / cnt.clamp(min=1), torch.full_like(cnt, float("nan")))
    return all_ep, vis_ep


@torch.no_grad()
def eval_ro(model, d):
    model.eval()
    return episode_errors(rollout(model, d.feats, d.P[:, 0], S), d)


def train_one(seed, trn, dv, va, epochs, device, mask_hidden):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AnticipationModel(arch="transformer", n_ctx=trn.feats.shape[1], k=trn.P.shape[2],
                              d=256, layers=4, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w_tr = weights(trn, not mask_hidden).float()                 # (N,S,K)
    best = (float("inf"), 0, None)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(trn.n, device=device)
        for i in range(0, trn.n, 32):
            idx = perm[i:i + 32]
            P, w = trn.P[idx], w_tr[idx]
            pred = model(trn.feats[idx], P[:, :-1])
            sq = ((pred - P[:, 1:]) ** 2).mean(-1)                # (B,S,K)
            loss = (sq * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        a_e, v_e = eval_ro(model, dv)
        sel = (torch.nanmean(v_e) if mask_hidden else a_e.mean()).item()
        if sel < best[0]:
            best = (sel, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    a_e, v_e = eval_ro(model, va)
    return a_e.cpu(), v_e.cpu(), best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sg", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mask-hidden", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_all = SubgoalData(a.data, "train", k=a.k, goal=True, pool=a.pool, sg_dir=a.sg, device=device)
    va_all = SubgoalData(a.data, "val", k=a.k, goal=True, pool=a.pool, sg_dir=a.sg, device=device)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(tr_all.n, generator=g).to(device)
    n_dev = tr_all.n // 10
    dev_idx, trn_idx = perm[:n_dev], perm[n_dev:]
    trn, dv = Sub(tr_all, trn_idx), Sub(tr_all, dev_idx)
    va = Sub(va_all, torch.arange(va_all.n, device=device))

    share = weights(va, False).sum().item() / weights(va, True).sum().item() * 100
    print(f"[{a.sg} | k={a.k} | mask_hidden={a.mask_hidden}] train {trn.n} | dev {dv.n} | val {va.n} | "
          f"mean J (val) {va.J.float().mean():.2f} | target entries visible (val) {share:.1f}%")

    stay_a, stay_v = episode_errors(va.P[:, :1].expand(-1, S, -1, -1), va)
    s_all, s_vis = stay_a.mean().item(), torch.nanmean(stay_v).item()

    runs = []
    for s in a.seeds:
        a_e, v_e, ep, sel = train_one(s, trn, dv, va, a.epochs, device, a.mask_hidden)
        runs.append((a_e.mean().item(), torch.nanmean(v_e).item()))
        print(f"  seed {s}: best dev epoch {ep:2d} | dev {sel:.2f} | VAL all {runs[-1][0]:.2f} | VAL visible {runs[-1][1]:.2f}", flush=True)

    r = np.array(runs)
    print(f"\n{'val rollout error (px)':24s} {'all keypoints':>20s} {'visible only':>20s}")
    print(f"{'stay':24s} {s_all:20.2f} {s_vis:20.2f}")
    print(f"{'transformer + goal':24s} {r[:, 0].mean():13.2f} +/- {r[:, 0].std():4.2f} {r[:, 1].mean():13.2f} +/- {r[:, 1].std():4.2f}")
    print(f"{'gain over stay':24s} {(s_all - r[:, 0].mean()) / s_all * 100:19.1f}% {(s_vis - r[:, 1].mean()) / s_vis * 100:19.1f}%")


if __name__ == "__main__":
    main()
