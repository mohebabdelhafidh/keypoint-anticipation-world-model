"""Train a subgoal anticipation model and compare it with simple baselines.

Errors are mean per-keypoint L2 distance in PIXELS (128px images), averaged over valid subgoal steps.
'rollout'        = the model feeds on its own predictions (what happens at inference time).
'teacher-forced' = the model is always given the true previous subgoal (easier).
--no-image zeroes the image features: the model then sees only the initial keypoints.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from kawm.data.subgoal_dataset import SCALE, SubgoalData
from kawm.models.anticipation import AnticipationModel, rollout

S = 11  # max subgoal steps


def valid_mask(J, device):
    return torch.arange(S, device=device)[None] < J[:, None]


def summarize(pred, target, valid):
    e = (pred - target).norm(dim=-1).mean(-1) * SCALE  # (B,S) pixels
    per = [e[:, j][valid[:, j]].mean().item() if valid[:, j].any() else float("nan") for j in range(S)]
    return e[valid].mean().item(), per


@torch.no_grad()
def evaluate(model, d, do_rollout=True):
    model.eval()
    valid, tgt = valid_mask(d.J, d.P.device), d.P[:, 1:]
    tf = summarize(model(d.feats, d.P[:, :-1]), tgt, valid)
    ro = summarize(rollout(model, d.feats, d.P[:, 0], S), tgt, valid) if do_rollout else None
    return tf, ro


def baselines(tr, va):
    v_tr, v_va = valid_mask(tr.J, tr.P.device), valid_mask(va.J, va.P.device)
    delta = (tr.P[:, 1:] - tr.P[:, :-1]).mean(2, keepdim=True)          # (N,S,1,2)
    m = v_tr[..., None, None].float()
    mean_delta = (delta * m).sum(0) / m.sum(0).clamp(min=1)              # (S,1,2)
    tgt = va.P[:, 1:]
    stay = va.P[:, :1].expand(-1, S, -1, -1)
    drift = va.P[:, :1] + mean_delta.cumsum(0)[None]
    rollout_base = {"stay": summarize(stay, tgt, v_va), "mean-drift": summarize(drift, tgt, v_va)}
    copy_prev_tf = summarize(va.P[:, :-1], tgt, v_va)  # teacher-forced baseline: copy the TRUE previous subgoal
    return rollout_base, copy_prev_tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["gru", "transformer"], required=True)
    ap.add_argument("--no-image", action="store_true", help="zero the image features (ablation)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=0, help="0 = 2 for gru, 4 for transformer")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = SubgoalData(a.data, "train", device=dev), SubgoalData(a.data, "val", device=dev)
    if a.no_image:
        tr.feats, va.feats = torch.zeros_like(tr.feats), torch.zeros_like(va.feats)
    tag = a.arch + ("_noimg" if a.no_image else "")
    print(f"[{tag}] train episodes {tr.n} | val episodes {va.n} | image features: {'OFF' if a.no_image else 'on'}")
    layers = a.layers or (2 if a.arch == "gru" else 4)
    model = AnticipationModel(arch=a.arch, d=a.d, layers=layers, dropout=a.dropout).to(dev)
    print(f"{a.arch}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {layers} layers")

    rollout_base, copy_prev_tf = baselines(tr, va)
    for k, (v, _) in rollout_base.items():
        print(f"baseline {k:11s} val rollout error:        {v:.2f} px")
    print(f"baseline copy-previous val teacher-forced error: {copy_prev_tf[0]:.2f} px")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    ckpt, best, best_ep = f"checkpoints/{tag}.pt", float("inf"), 0
    vtr = valid_mask(tr.J, dev)
    log = open(f"outputs/logs/{tag}.csv", "w")
    log.write("epoch,train_loss,train_tf_px,val_tf_px,val_rollout_px\n")
    last = None

    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(tr.n, device=dev)
        tot, cnt = 0.0, 0
        for i in range(0, tr.n, a.bs):
            idx = perm[i:i + a.bs]
            P, v = tr.P[idx], vtr[idx]
            pred = model(tr.feats[idx], P[:, :-1])
            loss = ((pred - P[:, 1:]) ** 2).mean(dim=(-1, -2))[v].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, cnt = tot + loss.item(), cnt + 1
        sched.step()

        (tr_tf, _), _ = evaluate(model, tr, do_rollout=False)
        (va_tf, _), (va_ro, _) = evaluate(model, va)
        last = (ep, va_tf, va_ro)
        log.write(f"{ep},{tot / cnt:.5f},{tr_tf:.3f},{va_tf:.3f},{va_ro:.3f}\n")
        log.flush()
        mark = ""
        if va_ro < best:
            best, best_ep = va_ro, ep
            torch.save({"model": model.state_dict(), "args": vars(a), "layers": layers}, ckpt)
            mark = "  <- best"
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            print(f"epoch {ep:3d} | train loss {tot / cnt:.4f} | train tf {tr_tf:.2f} px | "
                  f"val tf {va_tf:.2f} px | val rollout {va_ro:.2f} px{mark}")
    log.close()

    model.load_state_dict(torch.load(ckpt)["model"])
    (tf, tf_per), (ro, ro_per) = evaluate(model, va)
    print(f"\n[{tag}] BEST (epoch {best_ep}): val rollout {ro:.2f} px | teacher-forced {tf:.2f} px")
    print(f"[{tag}] LAST (epoch {last[0]}): val rollout {last[2]:.2f} px | teacher-forced {last[1]:.2f} px")
    print(f"copy-previous baseline (teacher-forced): {copy_prev_tf[0]:.2f} px")
    print("rollout error per subgoal step (px), best epoch:")
    print("step         " + " ".join(f"{j + 1:6d}" for j in range(S)))
    for name, per in [(tag, ro_per)] + [(k, v[1]) for k, v in rollout_base.items()]:
        print(f"{name:12s} " + " ".join(f"{x:6.2f}" for x in per))


if __name__ == "__main__":
    main()
