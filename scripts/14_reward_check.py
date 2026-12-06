"""ReLAM reward (paper Eq. 3-5) replayed on real demonstrations. No training.

Reward (my constants, paper gives only the form):
  l      = mean over keypoints of L2 distance to the current subgoal               (Eq. 3)
  r_dense= piecewise-linear decreasing function of l, steeper near the target        (Eq. 5)
  r      = r_dense + stage_bonus * [l <= theta] (+ final_bonus when the last stage completes)   (Eq. 4)
When l <= theta the next subgoal becomes the target. The episode ends when the last stage completes.
Pixels are on 128px images.

Sections:
  1 stage distances          how far the next subgoal is when a stage starts (calibrates lmax / theta)
  2 within-stage progress    does the distance to the subgoal fall during the demo segment? (Eq.2 linear-segment check)
  3 ranking                  real demo vs stay-still / reversed / shuffled trajectories, true subgoals
  4 predicted subgoals       (--ckpt) replay the real demo against model-predicted subgoals; null = another episode's subgoals
Uses the TRUE number of subgoals J per episode also for predictions (the model has no stopping rule).
"""
import argparse, glob
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

S = 11


def make_reward(lmax):
    L = np.array([0, .07, .17, .33, .67, 1.0]) * lmax
    B = np.array([1.0, .8, .55, .3, .1, 0.0])
    return L, B, (lambda l: float(np.interp(l, L, B)))


def load_eps(root, sg, split, k, jmin=2, jmax=11):
    eps = []
    for f in sorted(glob.glob(f"{root}/{sg}/{split}/ep_*.npz")):
        with np.load(f) as d:
            sgl, kp, keys = d["subgoals"], d["kp_tracks"], d["keyframes"]
        J = len(sgl) - 1
        if sgl.shape[1] != k or not (jmin <= J <= jmax):
            continue
        eps.append(dict(name=Path(f).stem, traj=kp.astype(np.float64), keys=keys,
                        start=sgl[0].astype(np.float64), goals=sgl[1:].astype(np.float64)))
    return eps


def replay(traj, goals, r_dense, theta, sb, fb):
    T, J = len(traj), len(goals)
    s, total, done_at = 0, 0.0, []
    for t in range(1, T):
        l = np.linalg.norm(traj[t] - goals[s], axis=-1).mean()
        r = r_dense(l)
        if l <= theta:
            r += sb
            done_at.append(t)
            s += 1
            if s == J:
                total += r + fb
                break
        total += r
    return total, s, done_at


def min_dist(traj, goals):
    """(J,) min over frames 1..T-1 of the mean-over-keypoints L2 distance to each goal."""
    return np.linalg.norm(traj[1:, None] - goals[None], axis=-1).mean(-1).min(0)


def predicted_goals(a, eps, device):
    from kawm.data.subgoal_dataset import SubgoalData
    from kawm.models.anticipation import AnticipationModel, rollout
    files = sorted(glob.glob(f"{a.ckpt}_seed*.pt"))
    if not a.ensemble:
        files = files[:1]
    cks = [torch.load(f, map_location=device) for f in files]
    cfg = cks[0]["cfg"]
    d = SubgoalData(a.data, a.split, k=cfg["k"], goal=not cfg["first_only"], pool=cfg["pool"],
                    sg_dir=cfg["sg"], device=device)
    preds = []
    for ck in cks:
        c = ck["cfg"]
        m = AnticipationModel(arch="transformer", n_ctx=c["n_ctx"], k=c["k"], d=c["d"], layers=c["layers"],
                              dropout=0.0, aux_goal=c["aux"] > 0).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        preds.append(rollout(m, d.feats, d.P[:, 0], S))
    p = ((torch.stack(preds).mean(0) + 1.0) * 64.0).cpu().numpy().astype(np.float64)   # (N,S,K,2) px
    idx = {n: i for i, n in enumerate(d.names)}
    return {e["name"]: p[idx[e["name"]]] for e in eps if e["name"] in idx}, cfg, len(files)


def q(x, qs=(10, 25, 50, 75, 90)):
    return " ".join(f"p{p}={np.percentile(x, p):5.1f}" for p in qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sg", default="subgoals_k4_m3_M12")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--split", default="val")
    ap.add_argument("--theta", type=float, default=3.0)
    ap.add_argument("--lmax", type=float, default=30.0)
    ap.add_argument("--stage-bonus", type=float, default=1.0)
    ap.add_argument("--final-bonus", type=float, default=5.0)
    ap.add_argument("--ckpt", default="", help="checkpoint prefix, e.g. checkpoints/F0_first_only")
    ap.add_argument("--ensemble", action="store_true", help="average the seed models' predictions")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.ckpt:
        files = sorted(glob.glob(f"{a.ckpt}_seed*.pt"))
        if not files:
            raise SystemExit(f"no checkpoints match {a.ckpt}_seed*.pt")
        c0 = torch.load(files[0], map_location="cpu")["cfg"]
        a.sg, a.k = c0["sg"], c0["k"]
    eps = load_eps(a.data, a.sg, a.split, a.k)
    L, B, r_dense = make_reward(a.lmax)
    sl = (B[1:] - B[:-1]) / (L[1:] - L[:-1])
    print(f"{a.sg} | {a.split} | {len(eps)} episodes | theta {a.theta} px | stage bonus {a.stage_bonus} | final bonus {a.final_bonus}")
    print("dense reward breakpoints (px -> reward): " + ", ".join(f"{l:.0f}->{b:.2f}" for l, b in zip(L, B)))
    print("segment slopes (reward per px):          " + ", ".join(f"{s:.3f}" for s in sl) + "  (steeper near the target)\n")

    # 1 stage distances
    d0 = np.concatenate([np.linalg.norm(np.concatenate([e["start"][None], e["goals"][:-1]]) - e["goals"], axis=-1).mean(-1)
                         for e in eps])
    print("1) stage distances (mean keypoint distance from the start of a stage to its subgoal, px)")
    print(f"   {len(d0)} stages | {q(d0)}")
    print(f"   share beyond lmax ({a.lmax:.0f} px, dense reward flat at 0): {(d0 > a.lmax).mean() * 100:.1f}% | "
          f"share already within theta ({a.theta} px): {(d0 <= a.theta).mean() * 100:.1f}%\n")

    # 2 within-stage progress
    frac, rho = [], []
    for e in eps:
        for j in range(1, len(e["keys"])):
            t0, t1 = e["keys"][j - 1], e["keys"][j]
            if t1 - t0 < 2:
                continue
            l = np.linalg.norm(e["traj"][t0:t1 + 1] - e["goals"][j - 1], axis=-1).mean(-1)
            frac.append(float((np.diff(l) < 0).mean()))
            r = float(spearmanr(np.arange(len(l)), l)[0])
            if not np.isnan(r):
                rho.append(r)
    rho = np.array(rho)
    print("2) within-stage progress along the real demo (distance to the stage's own subgoal)")
    print(f"   {len(frac)} stages | steps where the distance falls: {np.mean(frac) * 100:.1f}% | "
          f"Spearman(time, distance): median {np.median(rho):.2f}, share < -0.7: {(rho < -0.7).mean() * 100:.1f}%, "
          f"share >= 0: {(rho >= 0).mean() * 100:.1f}%\n")

    # 3 ranking (true goals)
    rng = np.random.default_rng(0)
    alts = {"real demo": lambda t: t,
            "stay still": lambda t: np.repeat(t[:1], len(t), axis=0),
            "played backwards": lambda t: t[::-1],
            "frames shuffled": lambda t: np.concatenate([t[:1], t[1:][rng.permutation(len(t) - 1)]])}
    res = {k: [] for k in alts}
    early = []
    for e in eps:
        J = len(e["goals"])
        for k, f in alts.items():
            tot, s, done = replay(f(e["traj"]), e["goals"], r_dense, a.theta, a.stage_bonus, a.final_bonus)
            res[k].append((tot, s / J))
            if k == "real demo":
                early += [done[i] - e["keys"][i + 1] for i in range(len(done))]
    base = np.array(res["real demo"])
    early = np.array(early)
    print("3) reward ranking with the TRUE subgoals (episode ends on completion)")
    print(f"   {'trajectory':18s} {'mean return':>12s} {'stages done':>12s} {'demo return higher in':>22s}")
    for k, v in res.items():
        v = np.array(v)
        cmp = "" if k == "real demo" else f"{(base[:, 0] > v[:, 0]).mean() * 100:20.1f}%"
        print(f"   {k:18s} {v[:, 0].mean():12.2f} {v[:, 1].mean() * 100:11.1f}% {cmp}")
    print(f"   stages completed >= 2 frames before their keyframe: {(early <= -2).mean() * 100:.1f}% "
          f"(mean {early.mean():.1f} frames)\n")

    # 4 predicted subgoals
    if a.ckpt:
        pred, cfg, n_models = predicted_goals(a, eps, device)
        names = [e["name"] for e in eps if e["name"] in pred]
        E = {e["name"]: e for e in eps}
        done_frac, md_pred, md_null = [], [], []
        for i, n in enumerate(names):
            e = E[n]
            J = len(e["goals"])
            pg = pred[n][:J]
            _, s, _ = replay(e["traj"], pg, r_dense, a.theta, a.stage_bonus, a.final_bonus)
            done_frac.append(s / J)
            md_pred += list(min_dist(e["traj"], pg))
            og = E[names[(i + 1) % len(names)]]["goals"]
            og = np.concatenate([og, np.repeat(og[-1:], max(0, J - len(og)), axis=0)])[:J]
            md_null += list(min_dist(e["traj"], og))
        md_pred, md_null = np.array(md_pred), np.array(md_null)
        print(f"4) PREDICTED subgoals ({a.ckpt}, {n_models} model(s){' averaged' if a.ensemble else ''}; "
              f"first_only={cfg['first_only']}, aux={cfg['aux']}) | {len(names)} episodes")
        print(f"   stages the real demo completes (sequentially, theta {a.theta} px): {np.mean(done_frac) * 100:.1f}%")
        print("   closest the real demo gets to each subgoal at ANY frame >= 1 (px):")
        print(f"   {'predicted subgoals':20s} {q(md_pred)} | within 3: {(md_pred <= 3).mean() * 100:4.1f}% "
              f"within 10: {(md_pred <= 10).mean() * 100:4.1f}%")
        print(f"   {'null (other episode)':20s} {q(md_null)} | within 3: {(md_null <= 3).mean() * 100:4.1f}% "
              f"within 10: {(md_null <= 10).mean() * 100:4.1f}%")


if __name__ == "__main__":
    main()
