"""Subgoal-conditioned offline policies on the ReLAM-style offline dataset: behavior cloning (BC) and IQL.

Inputs: RGB image (DQN-style 3-layer CNN), current keypoints, target subgoal keypoints (+ their difference).
Outputs: 6 continuous action dims (clipped at the train 0.5/99.5 percentiles, standardized) + gripper logit (binary).
BC  : MSE on the 6 dims + BCE on the gripper.
IQL : twin Q, value net with expectile loss, advantage-weighted policy extraction, w = min(exp(beta * A), 100).
      Target Q heads reuse the online encoder (detached). Rewards are multiplied by --reward-scale.
      By default the policy/value heads read DETACHED encoder features (the encoder is trained by the Q loss only).
Train images get a random shift (+-4 px) unless --no-aug (a common pixel-RL trick, not from the paper).
Evaluation is OFFLINE on val, at the LAST step (nothing is selected on val). No simulator -> no success rate.

Ablation flags:
  --no-target   : drop the target subgoal (and the difference) from the inputs; the 4 evaluation rows are then identical
  --no-image    : drop the image (images are not even loaded)
  --freeze-enc  : the CNN keeps its random initialization (no training)
  --pi-grad     : IQL only, the policy loss also updates the encoder
  --stage-feat  : add stage index and number of stages left (/10) to the inputs (a diagnostic, not in the paper)
Target variants on val:
  true                : true subgoals, true stage schedule
  pred, demo stages   : predicted subgoals (anticipation ensemble), stage taken from the true-subgoal replay
  pred, own stages    : predicted subgoals, stage switching driven by the reward (theta from the dataset)
  null                : another episode's true subgoals (control: out-of-distribution target)
Predicted variants use the TRUE number of subgoals per episode (the anticipation model has no stopping rule).
Metrics: action MSE over the 6 standardized dims, gripper accuracy; baselines = predict the train mean / majority class.
IQL extras: Spearman(V, reward-to-go) on val, share of val transitions where Q(recorded action) > Q(random action),
advantage-weight statistics on train.
"""
import argparse, copy, glob
from itertools import chain

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from tqdm import tqdm

SCALE = 64.0
VARIANTS = ["true", "pred, demo stages", "pred, own stages", "null (other episode)"]


# ---------------------------------------------------------------- data
def load_split(root, split, device, load_images=True):
    d = np.load(f"{root}/offline/{split}.npz")
    names = [str(n) for n in d["names"]]
    ep, t = d["ep"], d["t"]
    E = len(names)
    starts = np.searchsorted(ep, np.arange(E))
    ends = np.searchsorted(ep, np.arange(E), side="right")
    if load_images:
        imgs = np.empty((len(ep), 128, 128, 3), np.uint8)
        for e, name in enumerate(tqdm(names, desc=f"images {split}")):
            with np.load(f"{root}/{split}/{name}.npz", allow_pickle=True) as z:
                im = z["images"]
            imgs[starts[e]:ends[e]] = im[t[starts[e]:ends[e]]]
    else:
        imgs = np.zeros((len(ep), 1, 1, 3), np.uint8)   # placeholder, never used by the encoder
    out = dict(names=names, ep=ep, t=t, stage=d["stage"], reward=d["reward"].astype(np.float32),
               done=d["done"].astype(bool), action=d["action"].astype(np.float32), kp=d["kp"], kp_next=d["kp_next"],
               target=d["target"], ep_goals=d["ep_goals"], ep_J=d["ep_J"], theta=float(d["theta"]),
               starts=starts, ends=ends)
    out["img"] = torch.from_numpy(imgs).to(device)
    return out


def action_stats(a):
    lo, hi = np.percentile(a[:, :6], [0.5, 99.5], axis=0)
    c = np.clip(a[:, :6], lo, hi)
    return lo, hi, c.mean(0), c.std(0) + 1e-8


def prep_actions(a, st):
    lo, hi, mu, sd = st
    return ((np.clip(a[:, :6], lo, hi) - mu) / sd).astype(np.float32), (a[:, 6] > 0.5).astype(np.float32)


def vec(kp, tgt, no_target=False, extra=None):
    k, g = kp / SCALE - 1.0, tgt / SCALE - 1.0
    n = len(k)
    parts = [k.reshape(n, -1)]
    if not no_target:
        parts += [g.reshape(n, -1), (g - k).reshape(n, -1)]
    if extra is not None:
        parts.append(extra)
    return np.concatenate(parts, 1).astype(np.float32)


def stage_extra(d, stage):
    J = d["ep_J"][d["ep"]]
    return (np.stack([stage, J - stage], 1) / 10.0).astype(np.float32)


def prep_img(u8):
    return u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5


def random_shift(x, pad=4):
    n, c, h, w = x.size()
    x = F.pad(x, (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device, dtype=x.dtype)[:h]
    arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype) * (2.0 / (h + 2 * pad))
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


# ---------------------------------------------------------------- networks
def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Encoder(nn.Module):
    def __init__(self, vec_dim, use_img=True, feat=256):
        super().__init__()
        self.use_img = use_img
        if use_img:
            self.cnn = nn.Sequential(nn.Conv2d(3, 16, 8, 4), nn.ReLU(), nn.Conv2d(16, 32, 4, 2), nn.ReLU(),
                                     nn.Conv2d(32, 64, 3, 1), nn.ReLU(), nn.Flatten())      # 128 -> 31 -> 14 -> 12
            self.fc = nn.Sequential(nn.Linear(64 * 12 * 12, feat), nn.LayerNorm(feat), nn.Tanh())
        self.out_dim = (feat if use_img else 0) + vec_dim

    def forward(self, img, v):
        if not self.use_img:
            return v
        return torch.cat([self.fc(self.cnn(img)), v], 1)


class Agent(nn.Module):
    def __init__(self, vec_dim, iql, use_img=True):
        super().__init__()
        self.enc = Encoder(vec_dim, use_img)
        z = self.enc.out_dim
        self.pi = mlp(z, 7)                                   # 6 means + 1 gripper logit
        self.iql = iql
        if iql:
            self.q1, self.q2, self.v = mlp(z + 7, 1), mlp(z + 7, 1), mlp(z, 1)
            self.q1t, self.q2t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
            for p in chain(self.q1t.parameters(), self.q2t.parameters()):
                p.requires_grad_(False)


@torch.no_grad()
def embed(agent, img, vecs, bs=512):
    return torch.cat([agent.enc(prep_img(img[i:i + bs]), vecs[i:i + bs]) for i in range(0, len(vecs), bs)])


@torch.no_grad()
def evaluate(agent, img, var_vecs, A6, G):
    res = {}
    for name, vv in var_vecs.items():
        o = agent.pi(embed(agent, img, vv))
        se = (o[:, :6] - A6) ** 2
        res[name] = dict(mse=se.mean().item(), per=se.mean(0).cpu().numpy(),
                         acc=((o[:, 6] > 0).float() == G).float().mean().item())
    return res


# ---------------------------------------------------------------- predicted subgoals and stage schedules
def predicted_goals_px(a, va, device):
    from kawm.data.subgoal_dataset import SubgoalData
    from kawm.models.anticipation import AnticipationModel, rollout
    files = sorted(glob.glob(f"{a.ckpt}_seed*.pt"))
    if not files:
        raise SystemExit(f"no checkpoints match {a.ckpt}_seed*.pt")
    cks = [torch.load(f, map_location=device) for f in files]
    cfg = cks[0]["cfg"]
    d = SubgoalData(a.data, "val", k=cfg["k"], goal=not cfg["first_only"], pool=cfg["pool"], sg_dir=cfg["sg"],
                    text=cfg.get("text", False), device=device)
    preds = []
    for ck in cks:
        c = ck["cfg"]
        m = AnticipationModel(arch="transformer", n_ctx=c["n_ctx"], k=c["k"], d=c["d"], layers=c["layers"],
                              dropout=0.0, aux_goal=c["aux"] > 0).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        preds.append(rollout(m, d.feats, d.P[:, 0], 11))
    p = ((torch.stack(preds).mean(0) + 1.0) * SCALE).cpu().numpy()
    idx = {n: i for i, n in enumerate(d.names)}
    E, K = len(va["names"]), p.shape[2]
    G = np.zeros((E, 11, K, 2), np.float32)
    for e, n in enumerate(va["names"]):
        if n not in idx:
            raise SystemExit(f"{n} is missing from the anticipation model's val set")
        J = int(va["ep_J"][e])
        G[e, :J] = p[idx[n], :J]
        G[e, J:] = p[idx[n], J - 1]
    return G, len(files)


def own_schedule(kp_next, goals, theta):
    """Stage active at the start of each transition when stage switching is driven by the reward (l <= theta)."""
    J, s = len(goals), 0
    out = np.empty(len(kp_next), np.int64)
    for t in range(len(kp_next)):
        out[t] = s
        if np.linalg.norm(kp_next[t] - goals[s], axis=-1).mean() <= theta and s < J - 1:
            s += 1
    return out


def reward_to_go(va, gamma, scale):
    r, dn = va["reward"] * scale, va["done"]
    out = np.zeros(len(r))
    for s, e in zip(va["starts"], va["ends"]):
        g = 0.0
        for i in range(e - 1, s - 1, -1):
            g = r[i] + gamma * (0.0 if dn[i] else 1.0) * g
            out[i] = g
    return out


# ---------------------------------------------------------------- training
def run_one(algo, seed, TR, VA, var_vecs, a, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = len(TR["vec"])
    agent = Agent(TR["vec"].shape[1], algo == "iql", not a.no_image).to(device)
    if a.freeze_enc:
        for p in agent.enc.parameters():
            p.requires_grad_(False)
    params = [p for p in agent.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    aug = not a.no_aug and not a.no_image
    run, cnt, wrun = torch.zeros((), device=device), 0, torch.zeros((), device=device)
    for step in range(1, a.steps + 1):
        agent.train()
        idx = torch.randint(0, N, (a.batch,), device=device)
        img = prep_img(TR["img"][idx])
        if aug:
            img = random_shift(img)
        z = agent.enc(img, TR["vec"][idx])
        a6, g, a7 = TR["A6"][idx], TR["G"][idx], TR["A7"][idx]
        if algo == "bc":
            o = agent.pi(z)
            loss = F.mse_loss(o[:, :6], a6) + F.binary_cross_entropy_with_logits(o[:, 6], g)
        else:
            nxt = (idx + 1).clamp(max=N - 1)
            with torch.no_grad():
                imn = prep_img(TR["img"][nxt])
                if aug:
                    imn = random_shift(imn)
                zn = agent.enc(imn, TR["vec"][nxt])
                tq = TR["R"][idx] + a.gamma * (1.0 - TR["DONE"][idx]) * agent.v(zn).squeeze(1)
            qin = torch.cat([z, a7], 1)
            loss_q = F.mse_loss(agent.q1(qin).squeeze(1), tq) + F.mse_loss(agent.q2(qin).squeeze(1), tq)
            zd = z.detach()
            qd = torch.cat([zd, a7], 1)
            with torch.no_grad():
                qt = torch.min(agent.q1t(qd), agent.q2t(qd)).squeeze(1)
            diff = qt - agent.v(zd).squeeze(1)
            loss_v = (torch.abs(a.expectile - (diff < 0).float()) * diff ** 2).mean()
            w = torch.exp(a.beta * diff.detach()).clamp(max=100.0)
            o = agent.pi(z if a.pi_grad else zd)
            per = ((o[:, :6] - a6) ** 2).mean(1) + F.binary_cross_entropy_with_logits(o[:, 6], g, reduction="none")
            loss = loss_q + loss_v + (w * per).mean()
            wrun += w.mean().detach()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        if algo == "iql":
            with torch.no_grad():
                for tp, sp in zip(chain(agent.q1t.parameters(), agent.q2t.parameters()),
                                  chain(agent.q1.parameters(), agent.q2.parameters())):
                    tp.mul_(1 - a.tau).add_(sp, alpha=a.tau)
        run += loss.detach()
        cnt += 1
        if step % a.eval_every == 0 or step == a.steps:
            agent.eval()
            r = evaluate(agent, VA["img"], {"true": var_vecs["true"]}, VA["A6"], VA["G"])["true"]
            extra = f" | mean weight {(wrun / cnt).item():.2f}" if algo == "iql" else ""
            print(f"  [{algo} seed {seed}] step {step:6d} | train loss {(run / cnt).item():.4f}{extra} | "
                  f"val (true subgoals) MSE {r['mse']:.3f}, gripper acc {r['acc']:.3f}", flush=True)
            run.zero_(); wrun.zero_(); cnt = 0

    agent.eval()
    res = evaluate(agent, VA["img"], var_vecs, VA["A6"], VA["G"])
    if a.save:
        torch.save({"agent": agent.state_dict(), "algo": algo, "seed": seed}, f"checkpoints/policy_{algo}_seed{seed}.pt")
    if algo == "iql":
        with torch.no_grad():
            zv = embed(agent, VA["img"], var_vecs["true"])
            V = agent.v(zv).squeeze(1)
            qmin = lambda act: torch.min(agent.q1(torch.cat([zv, act], 1)), agent.q2(torch.cat([zv, act], 1))).squeeze(1)
            q_rec, q_oth = qmin(VA["A7"]), qmin(VA["A7"][torch.randperm(len(zv), device=device)])
            res["v_spearman"] = float(spearmanr(V.cpu().numpy(), VA["rtg"])[0])
            res["q_rank"] = (q_rec > q_oth).float().mean().item()
            sub = torch.randperm(N, device=device)[:4096]
            zt = embed(agent, TR["img"][sub], TR["vec"][sub])
            qd = torch.cat([zt, TR["A7"][sub]], 1)
            adv = torch.min(agent.q1t(qd), agent.q2t(qd)).squeeze(1) - agent.v(zt).squeeze(1)
            raw = torch.exp(a.beta * adv)
            w = raw.clamp(max=100.0)
            res["adv_mean"], res["adv_std"] = adv.mean().item(), adv.std().item()
            res["w_ess"] = ((w.sum() ** 2) / (len(w) * (w ** 2).sum())).item()
            res["w_clipped"] = (raw >= 100.0).float().mean().item()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints/F0_first_only", help="anticipation checkpoint prefix")
    ap.add_argument("--algo", choices=["bc", "iql", "both"], default="both")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--expectile", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--reward-scale", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-target", action="store_true")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--freeze-enc", action="store_true")
    ap.add_argument("--pi-grad", action="store_true")
    ap.add_argument("--stage-feat", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load_split(a.data, "train", device, load_images=not a.no_image)
    va = load_split(a.data, "val", device, load_images=not a.no_image)
    st = action_stats(tr["action"])
    A6t, Gt = prep_actions(tr["action"], st)
    A6v, Gv = prep_actions(va["action"], st)
    to = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    ex = (lambda d, s: stage_extra(d, s)) if a.stage_feat else (lambda d, s: None)

    TR = dict(img=tr["img"], vec=to(vec(tr["kp"], tr["target"], a.no_target, ex(tr, tr["stage"]))), A6=to(A6t),
              G=to(Gt), A7=to(np.concatenate([A6t, Gt[:, None]], 1)), R=to(tr["reward"] * a.reward_scale),
              DONE=to(tr["done"].astype(np.float32)))
    VA = dict(img=va["img"], A6=to(A6v), G=to(Gv), A7=to(np.concatenate([A6v, Gv[:, None]], 1)),
              rtg=reward_to_go(va, a.gamma, a.reward_scale))

    Gp, n_models = predicted_goals_px(a, va, device)
    ep, stage, E = va["ep"], va["stage"], len(va["names"])
    stage_own = np.empty_like(stage)
    for e in range(E):
        r = slice(va["starts"][e], va["ends"][e])
        stage_own[r] = own_schedule(va["kp_next"][r], Gp[e, :int(va["ep_J"][e])], va["theta"])
    e2 = (ep + 1) % E
    tg = {"true": va["target"],
          "pred, demo stages": Gp[ep, stage],
          "pred, own stages": Gp[ep, stage_own],
          "null (other episode)": va["ep_goals"][e2, np.minimum(stage, va["ep_J"][e2] - 1)]}
    stg = {"true": stage, "pred, demo stages": stage, "pred, own stages": stage_own, "null (other episode)": stage}
    var_vecs = {k: to(vec(va["kp"], v, a.no_target, ex(va, stg[k]))) for k, v in tg.items()}

    maj = float(Gt.mean() > 0.5)
    base_mse, base_acc = float((A6v ** 2).mean()), float((Gv == maj).mean())
    flags = " ".join(f for f in ["no-target", "no-image", "freeze-enc", "pi-grad", "stage-feat"]
                     if getattr(a, f.replace("-", "_")))
    print(f"\n[{a.name or 'run'}] flags: {flags or 'none'} | steps {a.steps} | seeds {a.seeds}")
    print(f"val transitions {len(ep)} | train {len(TR['vec'])} | anticipation models averaged: {n_models}")
    print(f"predicted-subgoal error vs true subgoals (px, mean keypoint distance over transitions): "
          f"{np.linalg.norm(tg['pred, demo stages'] - tg['true'], axis=-1).mean():.1f}")
    print(f"share of transitions where the reward-driven stage equals the demo's stage: {np.mean(stage_own == stage) * 100:.1f}%")
    print(f"baselines on val: predict-the-train-mean MSE {base_mse:.3f} | majority-class gripper accuracy {base_acc:.3f}\n")

    algos = ["bc", "iql"] if a.algo == "both" else [a.algo]
    results = {}
    for algo in algos:
        results[algo] = [run_one(algo, s, TR, VA, var_vecs, a, device) for s in a.seeds]

    ms = lambda xs: f"{np.mean(xs):.3f}" + (f" +/- {np.std(xs):.3f}" if len(xs) > 1 else "")
    print(f"\n=== OFFLINE evaluation on val, last step (seeds {a.seeds}); MSE in standardized units ===")
    if a.no_target:
        print("(--no-target: the four rows below are identical by construction)")
    print(f"{'algo':5s} | {'stage targets':22s} | {'action MSE':>17s} | {'gripper acc':>17s}")
    for algo in algos:
        for k in VARIANTS:
            rs = [r[k] for r in results[algo]]
            print(f"{algo.upper():5s} | {k:22s} | {ms([x['mse'] for x in rs]):>17s} | {ms([x['acc'] for x in rs]):>17s}")
    print(f"{'base':5s} | {'train mean / majority':22s} | {base_mse:17.3f} | {base_acc:17.3f}")
    for algo in algos:
        per = np.mean([r["true"]["per"] for r in results[algo]], 0)
        print(f"per-dimension MSE, {algo.upper()}, true subgoals: " + " ".join(f"{x:.2f}" for x in per))
    if "iql" in results:
        rs = results["iql"]
        print("\nIQL diagnostics:")
        print(f"   Spearman(V, reward-to-go) on val:                       {ms([r['v_spearman'] for r in rs])}")
        print(f"   Q(recorded action) > Q(random action) on val:           {ms([r['q_rank'] for r in rs])}")
        print(f"   advantage on train (mean / std):                        {ms([r['adv_mean'] for r in rs])} / {ms([r['adv_std'] for r in rs])}")
        print(f"   weights: effective-sample-size fraction / share clipped: {ms([r['w_ess'] for r in rs])} / {ms([r['w_clipped'] for r in rs])}")
    for algo in algos:
        line = " | ".join(f"{k}: mse {np.mean([r[k]['mse'] for r in results[algo]]):.3f} acc "
                          f"{np.mean([r[k]['acc'] for r in results[algo]]):.3f}" for k in VARIANTS[:1] + VARIANTS[1:3])
        if algo == "iql":
            line += (f" | V-rho {np.mean([r['v_spearman'] for r in results[algo]]):.3f}"
                     f" Q-rank {np.mean([r['q_rank'] for r in results[algo]]):.3f}")
        sd = np.std([r["true"]["mse"] for r in results[algo]]) if len(a.seeds) > 1 else float("nan")
        print(f"SUMMARY {a.name or 'run':14s} {algo} | true-mse seed-std {sd:.3f} | {line}")


if __name__ == "__main__":
    main()
