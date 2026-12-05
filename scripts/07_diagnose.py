"""Diagnostics for the anticipation models.

1. Per-episode error distribution (mean vs median vs tail) for 'stay' and the model.
2. Error split by whether the episode has an instruction text.
3. Seed noise: the model with and without image (and optionally the goal), several seeds. The best epoch
   is chosen on a dev slice held out from TRAIN (10%), so the val set is touched once per run.

--goal       : add last-frame (goal) features next to the first-frame features
--skip-noimg : skip the runs with zeroed image features

Errors are per-episode means of the per-keypoint L2 distance in pixels (128px images), rollout mode.
"""
import argparse, copy
import numpy as np
import torch

from kawm.data.subgoal_dataset import SCALE, SubgoalData
from kawm.models.anticipation import AnticipationModel, rollout

S = 11


class Sub:
    def __init__(self, d, idx, zero=False):
        self.P, self.J = d.P[idx], d.J[idx]
        self.feats = torch.zeros_like(d.feats[idx]) if zero else d.feats[idx]
        self.names = [d.names[i] for i in idx.tolist()]
        self.n = len(self.names)


def vmask(J):
    return torch.arange(S, device=J.device)[None] < J[:, None]


def ep_err(pred, tgt, J):
    e = (pred - tgt).norm(dim=-1).mean(-1) * SCALE  # (B,S)
    return (e * vmask(J)).sum(1) / J


@torch.no_grad()
def eval_ro(model, d):
    model.eval()
    return ep_err(rollout(model, d.feats, d.P[:, 0], S), d.P[:, 1:], d.J)


def train_one(arch, seed, trn, dev_, va, epochs, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    layers = 2 if arch == "gru" else 4
    model = AnticipationModel(arch=arch, n_ctx=trn.feats.shape[1], d=256, layers=layers, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    v = vmask(trn.J)
    best = (float("inf"), 0, None)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(trn.n, device=device)
        for i in range(0, trn.n, 32):
            idx = perm[i:i + 32]
            P, vv = trn.P[idx], v[idx]
            pred = model(trn.feats[idx], P[:, :-1])
            loss = ((pred - P[:, 1:]) ** 2).mean(dim=(-1, -2))[vv].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        d_err = eval_ro(model, dev_).mean().item()
        if d_err < best[0]:
            best = (d_err, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return eval_ro(model, va).cpu().numpy(), best[1], best[0]


def has_instruction(root, split, names):
    out = []
    for n in names:
        with np.load(f"{root}/{split}/{n}.npz", allow_pickle=True) as d:
            try:
                x = d["instruction"]
                x = x.item() if getattr(x, "shape", None) == () else x
                x = x.decode() if isinstance(x, bytes) else str(x)
            except Exception:
                x = ""
        out.append(bool(x.strip()))
    return np.array(out)


def dist(x):
    s = np.sort(x)[::-1]
    top = s[: max(1, int(np.ceil(0.05 * len(s))))].sum() / s.sum() * 100
    return (f"mean {x.mean():6.2f} | median {np.median(x):6.2f} | p90 {np.percentile(x, 90):6.2f} | "
            f"max {x.max():6.1f} | worst 5% of episodes = {top:4.1f}% of total error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--arch", default="transformer", choices=["gru", "transformer"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--goal", action="store_true")
    ap.add_argument("--skip-noimg", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_all = SubgoalData(a.data, "train", goal=a.goal, device=device)
    va_all = SubgoalData(a.data, "val", goal=a.goal, device=device)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(tr_all.n, generator=g).to(device)
    n_dev = tr_all.n // 10
    dev_idx, trn_idx = perm[:n_dev], perm[n_dev:]
    all_va = torch.arange(va_all.n, device=device)
    print(f"train {len(trn_idx)} | dev {n_dev} | val {va_all.n} | image tokens per episode {tr_all.feats.shape[1]}"
          f" ({'first + goal' if a.goal else 'first frame only'})")

    va = Sub(va_all, all_va)
    stay = ep_err(va.P[:, :1].expand(-1, S, -1, -1), va.P[:, 1:], va.J).cpu().numpy()
    has = has_instruction(a.data, "val", va.names)

    results = {}
    for zero in ((False,) if a.skip_noimg else (False, True)):
        tag = f"{a.arch}{'_goal' if a.goal else ''}{'_noimg' if zero else ''}"
        trn, dv = Sub(tr_all, trn_idx, zero), Sub(tr_all, dev_idx, zero)
        vz = Sub(va_all, all_va, zero)
        runs = []
        for s in a.seeds:
            err, ep, d_err = train_one(a.arch, s, trn, dv, vz, a.epochs, device)
            runs.append(err)
            print(f"[{tag}] seed {s}: best dev epoch {ep:2d} | dev {d_err:.2f} px | VAL {err.mean():.2f} px", flush=True)
        results[tag] = np.stack(runs)

    print("\n=== Seed noise (val rollout, per-episode mean, px) ===")
    print(f"stay                : {stay.mean():.2f}")
    for tag, r in results.items():
        m = r.mean(1)
        print(f"{tag:19s}: {m.mean():.2f} +/- {m.std():.2f}  (seeds: {', '.join(f'{x:.2f}' for x in m)})")

    print("\n=== Error distribution over val episodes (model = average over seeds) ===")
    print(f"{'stay':19s}: {dist(stay)}")
    for tag, r in results.items():
        print(f"{tag:19s}: {dist(r.mean(0))}")

    print("\n=== By instruction (mean px) ===")
    print(f"episodes with instruction: {has.sum()} | without: {(~has).sum()}")
    for name, e in [("stay", stay)] + [(t, r.mean(0)) for t, r in results.items()]:
        print(f"{name:19s}: with {e[has].mean():6.2f} | without {e[~has].mean():6.2f}")


if __name__ == "__main__":
    main()
