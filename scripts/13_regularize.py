"""Regularization + auxiliary goal loss + instruction token for the anticipation model (causal Transformer, 3 seeds).

--tok-drop p   : each context token is zeroed with probability p during training (all present at eval)
--noise-px s   : Gaussian noise (std s pixels) added to the INPUT keypoints in training; targets stay clean
--aux lam      : adds lam * MSE(goal head, true final keypoints); goal head reads only context tokens + P_0 (my own idea)
--first-only   : image tokens of the FIRST frame only (paper-style input); default also uses last-frame tokens
--text         : append one instruction-embedding token (run scripts/15_embed_instructions.py first)
--save         : save each seed's best-dev model to checkpoints/<name>_seed<S>.pt (used by scripts/14_reward_check.py)
Epoch choice: best DEV error (10% of train, same split seed as scripts 07/12). Val is used only for the final numbers.
Errors: rollout mode on val, pixels on 128px images; 'all' = every keypoint, 'visible' = keypoints the tracker sees
at the target subgoal. 'ensemble' = average of the seeds' predictions.
Prints one line starting with SUMMARY per run, and a SPLIT line (errors with / without instruction) if data/text exists.
"""
import argparse, copy, os

import numpy as np
import torch

from kawm.data.subgoal_dataset import SCALE, SubgoalData
from kawm.models.anticipation import AnticipationModel, rollout

S = 11


class Sub:
    def __init__(self, d, idx):
        self.P, self.J, self.vis, self.feats, self.has_text = d.P[idx], d.J[idx], d.vis[idx], d.feats[idx], d.has_text[idx]
        self.n = len(idx)


def valid(d):
    return (torch.arange(S, device=d.J.device)[None] < d.J[:, None])[..., None].expand(-1, -1, d.P.shape[2])


def episode_errors(pred, d):
    e = (pred - d.P[:, 1:]).norm(dim=-1) * SCALE                 # (B,S,K) px
    wa = valid(d).float()
    wv = (valid(d) & d.vis[:, 1:]).float()
    all_ep = (e * wa).sum((1, 2)) / wa.sum((1, 2))
    cnt = wv.sum((1, 2))
    vis_ep = torch.where(cnt > 0, (e * wv).sum((1, 2)) / cnt.clamp(min=1), torch.full_like(cnt, float("nan")))
    return all_ep, vis_ep


@torch.no_grad()
def val_rollout(model, d):
    model.eval()
    return rollout(model, d.feats, d.P[:, 0], S)


@torch.no_grad()
def goal_readout_error(model, d):
    model.eval()
    _, goal = model(d.feats, d.P[:, :1], return_goal=True)
    pg = d.P[torch.arange(d.n, device=d.P.device), d.J]
    return ((goal - pg).norm(dim=-1).mean(-1) * SCALE).mean().item()


def train_one(seed, trn, dv, va, a, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AnticipationModel(arch="transformer", n_ctx=trn.feats.shape[1], k=trn.P.shape[2], d=a.d,
                              layers=a.layers, dropout=a.dropout, aux_goal=a.aux > 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    w_tr = valid(trn).float()
    noise = a.noise_px / SCALE
    best = (float("inf"), 0, None)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(trn.n, device=device)
        for i in range(0, trn.n, 32):
            idx = perm[i:i + 32]
            P, w, f = trn.P[idx], w_tr[idx], trn.feats[idx]
            if a.tok_drop > 0:
                f = f * (torch.rand(f.shape[0], f.shape[1], 1, device=device) >= a.tok_drop).float()
            p_in = P[:, :-1]
            if noise > 0:
                p_in = p_in + torch.randn_like(p_in) * noise
            if a.aux > 0:
                pred, goal = model(f, p_in, return_goal=True)
            else:
                pred = model(f, p_in)
            sq = ((pred - P[:, 1:]) ** 2).mean(-1)                  # (B,S,K)
            loss = (sq * w).sum() / w.sum().clamp(min=1)
            if a.aux > 0:
                loss = loss + a.aux * ((goal - P[torch.arange(len(idx), device=device), trn.J[idx]]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        sel = episode_errors(val_rollout(model, dv), dv)[0].mean().item()
        if sel < best[0]:
            best = (sel, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sg", default="subgoals_k4_m3_M12")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tok-drop", type=float, default=0.0)
    ap.add_argument("--noise-px", type=float, default=0.0)
    ap.add_argument("--aux", type=float, default=0.0)
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    name = a.name or (f"dr{a.dropout}_wd{a.wd}_d{a.d}L{a.layers}_td{a.tok_drop}_nz{a.noise_px}_aux{a.aux}"
                      + ("_first" if a.first_only else "") + ("_text" if a.text else ""))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(k=a.k, goal=not a.first_only, pool=a.pool, sg_dir=a.sg, text=a.text, device=device)
    tr_all, va_all = SubgoalData(a.data, "train", **kw), SubgoalData(a.data, "val", **kw)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(tr_all.n, generator=g).to(device)
    n_dev = tr_all.n // 10
    trn, dv = Sub(tr_all, perm[n_dev:]), Sub(tr_all, perm[:n_dev])
    va = Sub(va_all, torch.arange(va_all.n, device=device))
    print(f"[{name}] context tokens {trn.feats.shape[1]} | train {trn.n} | dev {dv.n} | val {va.n} | "
          f"val with instruction {int(va.has_text.sum())}")

    stay_a, stay_v = episode_errors(va.P[:, :1].expand(-1, S, -1, -1), va)
    s_all, s_vis = stay_a.mean().item(), torch.nanmean(stay_v).item()

    runs, preds, goals, per_ep = [], [], [], []
    for s in a.seeds:
        model, ep, sel = train_one(s, trn, dv, va, a, device)
        if a.save:
            os.makedirs("checkpoints", exist_ok=True)
            cfg = dict(sg=a.sg, k=a.k, pool=a.pool, d=a.d, layers=a.layers, first_only=a.first_only,
                       aux=a.aux, text=a.text, n_ctx=trn.feats.shape[1])
            torch.save({"model": model.state_dict(), "cfg": cfg, "name": name, "seed": s},
                       f"checkpoints/{name}_seed{s}.pt")
        p = val_rollout(model, va)
        a_e, v_e = episode_errors(p, va)
        runs.append((a_e.mean().item(), torch.nanmean(v_e).item()))
        preds.append(p)
        per_ep.append(a_e)
        extra = ""
        if a.aux > 0:
            goals.append(goal_readout_error(model, va))
            extra = f" | goal read-out {goals[-1]:.2f} px"
        print(f"  seed {s}: best dev epoch {ep:2d} | dev {sel:.2f} | VAL all {runs[-1][0]:.2f} | "
              f"VAL visible {runs[-1][1]:.2f}{extra}", flush=True)

    r = np.array(runs)
    e_a, e_v = episode_errors(torch.stack(preds).mean(0), va)
    goal_txt = f" | goal read-out {np.mean(goals):.2f}" if goals else ""
    print(f"SUMMARY {name:32s} | all {r[:, 0].mean():.2f} +/- {r[:, 0].std():.2f} | visible {r[:, 1].mean():.2f} +/- {r[:, 1].std():.2f}"
          f" | ensemble all {e_a.mean():.2f} visible {torch.nanmean(e_v):.2f} | stay {s_all:.2f}/{s_vis:.2f}{goal_txt}")
    if va.has_text.any() and (~va.has_text).any():
        m = torch.stack(per_ep).mean(0)
        h = va.has_text
        print(f"SPLIT   {name:32s} | with instruction ({int(h.sum())}): model {m[h].mean():.2f} stay {stay_a[h].mean():.2f}"
              f" | without ({int((~h).sum())}): model {m[~h].mean():.2f} stay {stay_a[~h].mean():.2f}")


if __name__ == "__main__":
    main()
